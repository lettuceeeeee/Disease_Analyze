from main import inventory


def test_nested_data(tmp_path):
    folder = tmp_path / "matrix.txt"
    folder.mkdir()
    data = folder / "matrix.txt"
    data.write_text("test")
    assert inventory(tmp_path) == [data]
