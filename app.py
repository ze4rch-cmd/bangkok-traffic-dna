# start the website:  streamlit run app.py
# (the real code is in streamlit_app/)
import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).parent / "streamlit_app" / "app.py"), run_name="__main__")
