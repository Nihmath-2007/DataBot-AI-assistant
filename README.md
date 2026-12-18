# DataBot: AI data assistant

DataBot autonomously profiles, cleans, queries with SQLite, computes pandas statistics, generates Plotly visualizations, synthesizes verified business ideas, and outputs reports.

## Quick Start
1. Activate virtual environment:
   `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux)
2. Install dependencies:
   `pip install -r requirements.txt`
3. Configure `.env`:
   - `GEMINI_API_KEY`: Set with your Google GenAI key.
   - `GEMINI_MODEL`: Defaults to `gemini-3.5-flash-lite`.
   - `ANTHROPIC_API_KEY` (optional): For Claude models.
   - `OLLAMA_MODEL` (optional): For local models like `qwen3.5:4b`.
4. Launch the dashboard:
   `streamlit run app.py`
5. Upload your dataset (CSV or Excel) in the sidebar and click **Run Full Analysis**.
