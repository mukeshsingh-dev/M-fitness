---
title: M-fitness — AI Gym & Nutrition Assistant
emoji: 💪
colorFrom: orange
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# M-fitness - Gym and Nutrition Assistant

<img src="assets/arlo.png" alt="M-fitness icon" width="120" />

### M-fitness is an AI-powered workout, nutrition, and progress tracking chatbot

---

## Features

- Focus on gym training, hypertrophy/strength, and healthy eating
- Tool-based workout logging with validation for sets, reps, weight, cardio metrics, and dates
- Exercise progress lookup from the stored workout history
- Last-workout lookup rendered as a Markdown table with all sets
- Delete-last-workout action (removes workout and cascades to related sets)
- Export plans and routines to **TXT**, **Markdown**, or **PDF**
- Persistent storage with **SQLite**
- Persistent chat history
- Browser-based interface with **Gradio**
- Separate **Exercise Library** page with photorealistic studio animations, anatomical muscle impact heatmaps, and filters for muscle group, equipment, and training type
- **Personal Guide Training** tab with custom body goals (Bulky / Lean / Recomp / Strength), personalized Veg / Non-Veg / Eggetarian meal plans, 15/30/45/60/90-day schedules, daily check-in tracking, and Nightly Planned vs. Achieved reports
- Containerized setup with **Docker Compose**

---

## Tech Stack

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Gradio](https://img.shields.io/badge/Gradio-F97316?style=for-the-badge&logo=gradio&logoColor=white)](https://www.gradio.app/)
[![LangChain](https://img.shields.io/badge/LangChain-1c3c3c.svg?style=for-the-badge&logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Google Gemini](https://img.shields.io/badge/Google%20Gemini-4285F4?style=for-the-badge)](https://ai.google.dev/gemini-api/docs)
[![SQLite](https://img.shields.io/badge/SQLite-%2307405e.svg?style=for-the-badge&logo=sqlite&logoColor=white)](https://www.sqlite.org/)
[![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)

- **App UI**: Gradio ChatInterface
- **LLM Orchestration**: LangChain agent + tools
- **Model Provider**: Google Gemini (default `gemini-helium`, configurable via `MODEL` or the in-app **API & Model Settings** panel, plus a built-in Local Mode fallback when no API key is set)
- **Database**: SQLite (`fitness.db`)
- **Runtime/Packaging**: Python 3.11 + uv + Docker

---

## How It Works

1. User sends a fitness/nutrition question in the chat UI.
2. The LangChain agent applies a strict system prompt (fitness-only scope).
3. If needed, M-fitness calls tools to:
   - log workouts
   - fetch exercise progress
   - fetch last logged workout
   - delete last logged workout
   - save plans to TXT/MD/PDF
4. Workout data is validated and stored in SQLite.
5. M-fitness returns a final answer (and downloadable file if requested).

### Demo

#### Initial Screen (also when you click `New Chat` )
![initial_screen.png](assets/demo/images/initial_screen.png)

#### Workout Logging Example
![log_workout.png](assets/demo/images/log_workout.png)

#### Progress Query Example
![exercise_progress.png](assets/demo/images/exercise_progress.png)

#### Workout Plan Generation and File Saving Example
![workout_plan_1.png](assets/demo/images/workout_plan_1.png)
![workout_plan_2.png](assets/demo/images/workout_plan_2.png)
![workout_plan_3.png](assets/demo/images/workout_plan_3.png)

#### Exported Plan Example

📄[The generated workout plan](assets/demo/files/bd0e816b-29fc-4104-b1a7-9b6cde8d7290.pdf)

---

## Quick Start

### Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Google Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey))

### Clone the repo

```sh
git clone https://github.com/mukeshsingh-dev/M-fitness.git
```

### Environment Variables (`.env`)

Copy `.env.example` to `.env` in the project root (or enter your key directly in the in-app **API & Model Settings** panel):

```dotenv
GEMINI_API_KEY=<your_key> # Optional for Local Mode; required for full Gemini AI coaching (GOOGLE_API_KEY also works)
GRADIO_SECRET=<your_secret> # Optional: for encrypted persistent chat history
GRADIO_STORAGE_KEY=<your_storage_key> # Optional: for persistent chat history
MODEL=gemini-helium # Optional (default=gemini-helium; also supports gemini-4-hydrogen, gemini-4-neon, gemini-4-carbon, gemini-3.5-flash-lite)
FITNESS_DB_PATH=<desired_db_path> # Optional (default=fitness.db)
GRADIO_TEMP_DIR=<optional_temp_dir> # Optional (Random is used by default)
```

### Local Setup

1. Install dependencies:

```sh
uv sync
```

2. Run the app:

```sh
uv run python src/app.py
```

3. Open in browser: `http://localhost:7860`

### Docker Setup

```sh
docker compose up -d --build
```

Then open `http://localhost:7860`.

### Free Public Deployment (Hugging Face Spaces)

1. Go to [Hugging Face Spaces](https://huggingface.co/spaces) and click **New Space**.
2. Set **Space name** (e.g., `m-fitness`), choose **Docker** SDK, select **CPU basic · 2 vCPU · 16 GB (Free)**, and set visibility to **Public**.
3. Under **Settings → Variables and secrets**, add:
   - Secret: `GEMINI_API_KEY` = your Google AI Studio Gemini key
   - Variable (optional): `MODEL` = `gemini-helium`
4. Push this repository to your Space (or link via GitHub Actions). Your app will build automatically and go live at `https://huggingface.co/spaces/<your-username>/m-fitness` with per-browser private tracking for every user!

---

## Notes

- M-fitness is intentionally restricted to gym and nutrition topics.
- Generated files are stored in a temp directory configured via `GRADIO_TEMP_DIR`. If not configured, a random tempdir will be used.
- This project was completed as part of the **AI for Big Data course** in the **Big Data Technologies** master's program at **Sofia University**/**GATE Institute**.
