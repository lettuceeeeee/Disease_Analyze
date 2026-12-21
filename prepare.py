"""本地清洗与 Entrez 映射。所有输出均保存在 data/processed。"""
from pathlib import Path
from collections import defaultdict
import gzip
import hashlib
import json
import pandas as pd
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
CFG = yaml.safe_load((ROOT/'config.yaml').read_text(encoding='utf8'))
RAW = ROOT/CFG['raw']
REF = ROOT/'data/mapping'
OUT = ROOT/'data/processed'
OUT.mkdir(exist_ok=True, parents=True)
stats = {}
audit = []


def save(df, name):
    df.to_csv(OUT/f'{name}.csv', index=False)


def resolve(symbol, primary, aliases):
    # 不忽略大小写，优先官方符号；歧义别名不强制选取。
    ids = primary.get(symbol) or aliases.get(symbol, set())
    if len(ids) != 1:
        return None, 'ambiguous' if ids else 'missing'
    return next(iter(ids)), 'official' if symbol in primary else 'alias'


def setup():
    info = pd.read_csv(REF/'gene_info.gz', sep='\t', dtype=str, keep_default_na=False,
                       usecols=['#tax_id','GeneID','Symbol','Synonyms'])
    info = info[info['#tax_id']=='9606']
    assert len(info) and info.GeneID.is_unique
    primary, aliases = defaultdict(set), defaultdict(set)
    for gene, sym, other in info[['GeneID','Symbol','Synonyms']].values:
        primary[sym].add(gene)
        for alias in other.split('|'):
            if alias and alias != '-':
                aliases[alias].add(gene)
    save(info[['GeneID','Symbol']], 'entrez_reference')
    return primary, aliases


def mapped(source, pairs, ref):
    mapping = {}
    for key, symbol in pairs:
        gene, status = resolve(symbol, *ref)
        audit.append((source,key,symbol,gene,status))
        if gene:
            mapping[key] = gene
    return mapping


def diseases(ref):
    # 对完整表逐行扫描，只保留唯一符号和目标疾病记录。
    symbols, rows = set(), []
    with (RAW/'01_DISEASES/human_disease_textmining_full.tsv').open('rb') as f:
        for n, line in enumerate(f, 1):
            key, sym, did, name, z, conf, url = line.rstrip(b'\r\n').split(b'\t')
            symbols.add(sym)
            if name == b"Alzheimer's disease":
                assert did == b'DOID:10652'
                rows.append((sym.decode(),float(z),float(conf)))
    lookup = mapped('DISEASES', [(x.decode(),x.decode()) for x in sorted(symbols)], ref)
    ad = pd.DataFrame(rows, columns=['symbol','z','confidence'])
    ad['entrez'] = ad.symbol.map(lookup)
    ad['selected'] = (ad.z > 3) | (ad.confidence >= 3)
    save(ad,'ad_evidence')
    pos = ad[ad.selected].dropna().sort_values('z',ascending=False).drop_duplicates('entrez')
    save(pos,'ad_positive')
    save(pd.DataFrame({'entrez':sorted(set(lookup.values()))}),'all_disease_genes')
    stats['diseases'] = dict(rows=n, symbols=len(symbols), ad=len(ad),
                             selected=int(ad.selected.sum()), mapped_positive=len(pos))
    return set(pos.entrez), set(lookup.values())


def network(ref):
    info = pd.read_csv(REF/'string_info.gz', sep='\t', usecols=[0,1], dtype=str, keep_default_na=False)
    lookup = mapped('STRING',info.values,ref)
    nodes, edges = set(), {}
    high = missing = loops = 0
    with gzip.open(RAW/'02_STRING/9606.protein.links.v11.5.txt.gz','rt', encoding='ascii') as f:
        assert next(f).split() == ['protein1','protein2','combined_score']
        for n,line in enumerate(f,1):
            a,b,s = line.split()
            nodes.update((a,b))
            score = int(s)
            if score < CFG['ppi_min_score']:
                continue
            high += 1
            x,y = lookup.get(a),lookup.get(b)
            if not x or not y:
                missing += 1
            elif x == y:
                loops += 1
            else:
                pair = (x,y) if x < y else (y,x)
                edges[pair] = max(score,edges.get(pair,0))
    save(pd.DataFrame([(x,y,s) for (x,y),s in sorted(edges.items())],
                      columns=['a','b','score']), 'ppi_edges')
    universe = {lookup[p] for p in nodes if p in lookup}
    active = {x for pair in edges for x in pair}
    stats['network'] = dict(rows=n, proteins=len(nodes), genes=len(universe), high=high,
                            missing=missing, loops=loops, edges=len(edges), isolates=len(universe-active))
    return universe, active


def ontology(ref):
    go = pd.read_csv(RAW/'04_GO/goa_human.gaf.gz',sep='\t',comment='!',header=None,
                     usecols=[1,2,3,4,8,12],dtype=str,keep_default_na=False)
    bp = go[(go[8]=='P') & ~go[3].str.split('|').map(lambda x:'NOT' in x)
            & go[12].str.split('|').str[0].eq('taxon:9606')].copy()
    assert bp.groupby(1)[2].nunique().max() == 1
    lookup = mapped('GO',bp[[1,2]].drop_duplicates().values,ref)
    bp['entrez'] = bp[1].map(lookup)
    out = bp[['entrez',4]].dropna().drop_duplicates().rename(columns={4:'go_id'})
    save(out,'gene_go_bp')
    stats['go'] = dict(rows=len(go), bp=len(bp), pairs=len(out), genes=out.entrez.nunique())
    return set(out.entrez)



def history():
    """只读取 NCBI 人类记录。无替代编号的撤销记录标为 '-'。"""
    result = {}
    with gzip.open(REF/'gene_history.gz') as f:
        for row in f:
            if row.startswith(b'9606\t'):
                _, new, old, *_ = row.decode().split('\t')
                result[old] = new
    assert result
    return result


def probe_id(old, valid, replacements):
    if old in valid:
        return old, 'direct'
    seen = set()
    current = old
    while current in replacements and current not in seen:
        seen.add(current)
        current = replacements[current]
        if current in valid:
            return current, 'merged'
    return None, 'withdrawn' if current == '-' else 'unresolved'


def expression(ref):
    folder = RAW/'03_GEO'
    with (folder/'GPL4372.txt').open(encoding='utf8') as f:
        for line in f:
            if line.startswith('!platform_table_begin'):
                break
        platform = pd.read_csv(f,sep='\t',comment='!',dtype=str,keep_default_na=False).set_index('ID')
    meta, dyes = {}, {}
    with (folder/'GSE33000_series_matrix.txt').open(encoding='utf8') as f:
        for line in f:
            if line.startswith('!series_matrix_table_begin'):
                break
            # ch1 为参考池，受试者信息在 ch2。
            if line.startswith('!Sample_geo_accession'):
                accessions = [v.strip('"') for v in line.rstrip().split('\t')[1:]]
            if line.startswith('!Sample_label_ch'):
                key, *labels = line.rstrip().split('\t')
                dyes[key] = set(labels)
            if line.startswith('!Sample_characteristics_ch2'):
                values = [v.strip('"') for v in line.rstrip().split('\t')[1:]]
                key = values[0].partition(': ')[0]
                meta[key] = [v.partition(': ')[2] for v in values]
        mat = pd.read_csv(f,sep='\t',comment='!',index_col=0,na_values=['null'])
    mat.index = mat.index.astype(str)
    assert mat.index.is_unique and mat.index.isin(platform.index).all()
    assert list(mat.columns) == accessions and mat.columns.is_unique
    assert dyes == {'!Sample_label_ch1': {'"Cy3"'}, '!Sample_label_ch2': {'"Cy5"'}}
    with (REF/'GSM1423780.soft').open(encoding='utf8') as sample:
        header = []
        for line in sample:
            header.append(line)
            if line.startswith('!sample_table_begin'):
                break
        assert '#VALUE = Normalized log10 ratio (Cy5/Cy3) representing test/reference' in ''.join(header)
        check = pd.read_csv(sample,sep='\t',comment='!',index_col=0,na_values=['null'])
    check.index = check.index.astype(str)
    np.testing.assert_allclose(mat['GSM1423780'],check.loc[mat.index,'VALUE'],equal_nan=True)
    samples = pd.DataFrame(meta,index=mat.columns)
    samples['included'] = samples['disease status'].isin(["Alzheimer's disease","non-demented"])
    samples['missing'] = mat.isna().sum()
    save(samples.rename_axis('sample').reset_index(),'samples')
    mat = mat.loc[:,samples.included]
    valid = set().union(*ref[0].values())
    replacements = history()
    genes, details = [], []
    for probe,(gene,sym) in platform.loc[mat.index,['EntrezGeneID','ORF']].iterrows():
        gid, status = probe_id(gene, valid, replacements)
        details.append((probe,gene,sym,gid,status))
        genes.append(gid)
        audit.append(('GPL4372',probe,sym,gid,status))
    save(pd.DataFrame(details,columns=['probe','old_id','symbol','entrez','status']),'probe_mapping')
    grouped = mat.groupby(pd.Series(genes,index=mat.index,name='entrez')).mean()
    grouped.to_pickle(OUT/'expression.pkl')
    stats['geo'] = dict(samples=len(samples), included=mat.shape[1], probes=len(mat),
                        mapped=sum(g is not None for g in genes), genes=len(grouped),
                        missing=int(mat.isna().sum().sum()))
    return set(grouped.index)


def main():
    stats.clear()
    audit.clear()
    files = sorted(p for folder in [RAW,REF] for p in folder.rglob('*') if p.is_file())
    records = []
    for p in files:
        with p.open('rb') as f:
            records.append((p.relative_to(ROOT),p.stat().st_size,hashlib.file_digest(f,'sha256').hexdigest()))
    save(pd.DataFrame(records,columns=['path','bytes','sha256']),'inventory')
    ref = setup()
    pos, all_disease = diseases(ref)
    print(stats,flush=True)
    universe, active = network(ref)
    go = ontology(ref)
    expr = expression(ref)
    genes = pd.DataFrame({'entrez':sorted(universe)})
    for col, ids in [('active',active),('positive',pos),('negative_pool',all_disease-pos),
                     ('has_go',go),('has_expression',expr)]:
        genes[col] = genes.entrez.isin(ids)
    save(genes,'gene_universe')
    stats['coverage'] = genes.iloc[:,1:].sum().to_dict()
    mapping = pd.DataFrame(audit,columns=['source','id','symbol','entrez','status'])
    save(mapping,'mapping_audit')
    save(mapping[mapping.entrez.isna()],'unmapped')
    stats['mapping'] = pd.crosstab(mapping.source,mapping.status).to_dict('index')
    summary = json.dumps(stats,indent=2)
    (OUT/'summary.json').write_text(summary,encoding='utf8')
    print(summary)


if __name__ == '__main__':
    main()

