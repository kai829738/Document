# MicroXerox & PDF Merger Toolkit

Web app built with Gradio, PyMuPDF, and pypdf to merge PDFs in exact order and arrange 2–16 pages per sheet (including booklet mode) for mini printing.

## Run Locally

```bash
pip install -r requirements.txt
python app.py
---

### Deploy to GitHub and Render

<Sequence>
  <Step title="Create the repository locally">
    Create a folder named `pdf-toolkit`, save all 5 files above inside it, and test locally if desired with `python app.py`.
  </Step>
  <Step title="Push the project to GitHub">
    Create a new empty repository on GitHub, then run these commands inside your `pdf-toolkit` folder (replace `YOUR_USERNAME` and `YOUR_REPO`):

    ```bash
    git init
    git add .
    git commit -m "Initial commit: MicroXerox and PDF Merger app"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
    git push -u origin main
    ```
  </Step>
  <Step subtitle="Fastest path using render.yaml" title="Deploy on Render using Blueprint">
    Log in to **dashboard.render.com**, click **New +** and select **Blueprint**, connect your GitHub account, choose your `pdf-toolkit` repository, and click **Apply**. Render reads `render.yaml` and deploys automatically.
  </Step>
  <Step subtitle="Skip if Step 3 succeeded" title="Or configure manually as a Web Service">
    Click **New +** and choose **Web Service**, connect your repo, and set:
    * **Build Command:** `pip install -r requirements.txt`
    * **Start Command:** `python app.py`
    * **Environment Variable:** `PYTHON_VERSION` = `3.11.11`
    * **Instance Type:** Free
  </Step>
</Sequence>

Two Render Free Tier notes to keep in mind:
* **Cold starts:** Free instances spin down after 15 minutes of inactivity, so the first visit after idle time takes ~30–60 seconds to wake up.
* **Memory limit:** The free tier has 512 MB RAM; very large scanned PDFs (100+ MB) with high-DPI previews can hit the limit. If you regularly process huge books, lower the preview DPI in `inspect_and_preview` from `150` to `100`.

<ElicitationsGroup message="Want to enhance this deployment further?">
  <Elicitation label="Add a Dockerfile for faster, consistent Render builds" query="Add a Dockerfile to this MicroXerox and PDF Merger project and update render.yaml to deploy using Docker on Render."/>
  <Elicitation label="Add an Images-to-PDF tab to the app" query="Add a third tab to app.py that converts uploaded JPG and PNG images into a single ordered PDF and lets me send it to MicroXerox."/>
  <Elicitation label="Add password unlock support for encrypted PDFs" query="Update app.py so users can enter a password to unlock encrypted PDFs in both the MicroXerox and Merge PDFs tabs."/>
</ElicitationsGroup>
