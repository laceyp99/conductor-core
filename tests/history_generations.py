from pathlib import Path

from conductor_core import storage


def finalize_generation(
    store: storage.FilesystemArtifactStore, gen_id: str, monkeypatch, *, midi=b"midi"
):
    monkeypatch.setattr(storage, "_generate_id", lambda: gen_id)
    workspace = store.create_generation_workspace()
    Path(workspace.midi_path).write_bytes(midi)
    return store.finalize_generation(
        workspace=workspace,
        prompt=f"prompt {gen_id}",
        key="C",
        scale="major",
        model="model",
        provider="provider",
        temperature=0.2,
    )
