from ubm_cross_modal.data.download import missing_bytes, normalize_subjects, select, verify

MANIFEST = {
    "README": 10,
    "participants.tsv": 5,
    "stimuli/f001.bmp": 7,
    "sub-01/ses-meg/meg/sub-01_ses-meg_task-facerecognition_run-01_meg.fif": 100,
    "sub-01/ses-mri/anat/sub-01_ses-mri_T1w.nii.gz": 50,
    "sub-02/ses-meg/meg/sub-02_ses-meg_task-facerecognition_run-01_meg.fif": 100,
    ".gitattributes": 1,
}


def test_normalize_subjects():
    assert normalize_subjects(["1", "02", "sub-03", "emptyroom"]) == [
        "sub-01",
        "sub-02",
        "sub-03",
        "sub-emptyroom",
    ]


def test_select_excludes_mri_dotfiles_and_other_subjects():
    assert set(select(MANIFEST, ["sub-01"])) == {
        "README",
        "participants.tsv",
        "stimuli/f001.bmp",
        "sub-01/ses-meg/meg/sub-01_ses-meg_task-facerecognition_run-01_meg.fif",
    }


def test_verify_and_missing_bytes(tmp_path):
    files = {"README": 10, "a/b.fif": 100}
    (tmp_path / "README").write_bytes(b"x" * 10)
    (tmp_path / "a").mkdir()
    (tmp_path / "a/b.fif").write_bytes(b"x" * 40)
    assert verify(files, tmp_path) == ["a/b.fif"]
    assert missing_bytes(files, tmp_path) == 60
