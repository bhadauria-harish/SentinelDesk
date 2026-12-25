from sentineldesk import config
from sentineldesk.tools.file_tools import create_folder, list_files, search_files


def test_blocks_path_outside_approved_folders(tmp_path, monkeypatch):
    approved = tmp_path / "Approved"
    approved.mkdir()
    monkeypatch.setattr(config, "APPROVED_FOLDERS", [approved])

    result = list_files.invoke({"folder": str(tmp_path)})
    assert "Access denied" in result

    traversal = create_folder.invoke({"folder_name": "../escape", "parent_folder": str(approved)})
    assert "Access denied" in traversal


def test_create_list_and_search_in_approved_folder(tmp_path, monkeypatch):
    approved = tmp_path / "Desktop"
    approved.mkdir()
    monkeypatch.setattr(config, "APPROVED_FOLDERS", [approved])

    created = create_folder.invoke({"folder_name": "Notes", "parent_folder": "Desktop"})
    assert "Created folder 'Notes'" in created

    sample = approved / "Notes" / "lecture.pdf"
    sample.write_text("dummy")

    listed = list_files.invoke({"folder": "Desktop"})
    assert "Notes/" in listed

    found = search_files.invoke({"query": ".pdf", "folder": "Desktop"})
    assert "lecture.pdf" in found