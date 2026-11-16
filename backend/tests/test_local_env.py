from local_env import load_env_file


def test_env_file_loads_without_overriding_shell(tmp_path, monkeypatch):
    f = tmp_path / ".env"
    f.write_text('# comment\nCHOPSTICKS_A=from_file\nexport CHOPSTICKS_B="quoted"\nCHOPSTICKS_EMPTY=\nCHOPSTICKS_SHELL=from_file\n')
    for k in ("CHOPSTICKS_A", "CHOPSTICKS_B", "CHOPSTICKS_EMPTY"):
        monkeypatch.setenv(k, "")                   # registers k so monkeypatch restores it after the test
        monkeypatch.delenv(k)
    monkeypatch.setenv("CHOPSTICKS_SHELL", "from_shell")
    load_env_file(f)
    import os
    assert os.environ["CHOPSTICKS_A"] == "from_file"
    assert os.environ["CHOPSTICKS_B"] == "quoted"
    assert "CHOPSTICKS_EMPTY" not in os.environ          # a blank NASA_API_KEY= must not block the DEMO_KEY fallback
    assert os.environ["CHOPSTICKS_SHELL"] == "from_shell"
