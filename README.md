# Hackathon

## DawaCheck AI

DawaCheck AI is a smart medicine-checking application built and hosted as a Hugging Face Space. It leverages AI to help users verify medication information quickly and accurately.

### Project Structure

A Hugging Face Space is essentially a Git repository. The project consists of:

- `app.py` – Main application entry point
- `requirements.txt` – Python dependencies
- `data/` – Supporting data files

### Deploying to GitHub

To make the code publicly available on GitHub while still deploying through Hugging Face, follow these steps:

1. **Clone your Hugging Face Space** to your local machine:
   ```bash
   git clone https://huggingface.co/spaces/<username>/<space_name>
   ```

2. **Create a new empty repository on GitHub** and copy its URL (e.g. `https://github.com/<username>/<repo>.git`).

3. **Add GitHub as a second remote** inside the cloned Space folder:
   ```bash
   git remote add github https://github.com/<username>/<repo>.git
   ```

4. **Push the code to GitHub**:
   ```bash
   git push github main
   ```

### Ongoing Workflow

From this point on, you have two remotes:

- Push to **Hugging Face** (`origin`) to redeploy the live app.
- Push to **GitHub** (`github`) to keep the code publicly available for sharing and collaboration.

### Authentication

If Git prompts for a password:

- **Hugging Face**: use your Hugging Face access token instead of your account password.
- **GitHub**: use a GitHub personal access token or SSH key instead of your account password.