"""A fresh checkout can run the public planner without private artifacts."""
from pathlib import Path
import shutil

from streamlit.testing.v1 import AppTest


def test_public_demo_runs_without_training_artifacts(tmp_path):
    root=Path(__file__).resolve().parents[1]
    shutil.copy2(root/"app.py",tmp_path/"app.py")
    shutil.copytree(root/"src",tmp_path/"src",ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(root/"data/planner",tmp_path/"data/planner")
    assert not (tmp_path/"artifacts").exists()
    app=AppTest.from_file(str(tmp_path/"app.py"),default_timeout=60).run()
    assert not app.exception
    assert set(app.selectbox[1].options)=={"Food","Household","Leisure"}
    assert len(app.dataframe[0].value)==30
    app.selectbox[1].select("HOBBIES").run()
    assert not app.exception
    assert len(app.dataframe[0].value)==20
    assert all(label.startswith("Leisure item ") for label in app.selectbox[2].options)
    app.number_input[0].set_value(5).run()
    assert not app.exception
    assert any(metric.label=="Draft top-up" for metric in app.metric)
    assert any(button.label=="Export draft stock plan" for button in app.get("download_button"))
