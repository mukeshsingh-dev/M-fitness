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
- Separate **Exercise Library** page with search and filters for muscle group, equipment, and training type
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
- **Model Provider**: Google Gemini (The default model is `gemini-2.0-flash`, but it can be changed with the `MODEL` environment variable)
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
git clone https://github.com/BozhidarMindov/arlo-gym-nutrition-assistant.git
```

### Environment Variables (`.env`)

Create `.env` in the project root (used by both Local and Docker setup):

```dotenv
GEMINI_API_KEY=<your_key> # Required (GOOGLE_API_KEY also works)
GRADIO_SECRET=<your_secret> # Required for a persistent chat history
GRADIO_STORAGE_KEY=<your_storage_key> # Required for a persistent chat history
MODEL=<desired_gemini_model> # Optional (default=gemini-2.0-flash)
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

---

## Notes

- M-fitness is intentionally restricted to gym and nutrition topics.
- Generated files are stored in a temp directory configured via `GRADIO_TEMP_DIR`. If not configured, a random tempdir will be used.
- This project was completed as part of the **AI for Big Data course** in the **Big Data Technologies** master's program at **Sofia University**/**GATE Institute**.
