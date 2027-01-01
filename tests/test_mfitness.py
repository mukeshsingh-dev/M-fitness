import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

# Point DB to a temporary test file before importing app modules
_TEST_TMPDIR = tempfile.TemporaryDirectory()
os.environ["FITNESS_DB_PATH"] = os.path.join(_TEST_TMPDIR.name, "test_fitness.db")
os.environ["GRADIO_TEMP_DIR"] = _TEST_TMPDIR.name
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("GOOGLE_API_KEY", None)

SRC_DIR = str(Path(__file__).resolve().parent.parent / "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import app  # noqa: E402
from exercise_visuals import (  # noqa: E402
    EXERCISES,
    EXERCISE_GROUP_ORDER,
    EXERCISE_GROUPS,
    EXERCISE_METADATA,
    EXERCISE_POSTURE_CARDS,
    exercise_demo_html,
    get_exercises_for_group,
    get_gallery_cards_for_group,
    render_exercise_motion_svg,
)
from muscle_map import render_muscle_map_svg  # noqa: E402


class TestExerciseVisuals(unittest.TestCase):
    def test_all_51_exercises_grouped_with_photorealistic_motion_and_muscle_effect(self):
        self.assertEqual(len(EXERCISES), 51)
        self.assertEqual(len(EXERCISE_POSTURE_CARDS), 51)
        for img_path, _ in EXERCISE_POSTURE_CARDS:
            self.assertTrue(os.path.isfile(img_path), f"Missing gallery image: {img_path}")

        # Verify clean group-wise organization: every group has 7-9 exercises and zero duplicates
        grouped_all = []
        for grp in EXERCISE_GROUP_ORDER:
            grp_ex = EXERCISE_GROUPS[grp]
            self.assertGreaterEqual(len(grp_ex), 7, f"Group {grp} should have >= 7 exercises")
            grouped_all.extend(grp_ex)
        self.assertEqual(len(grouped_all), 51)
        self.assertEqual(len(set(grouped_all)), 51)
        self.assertEqual(len(get_exercises_for_group("Legs")), 9)
        self.assertEqual(len(get_exercises_for_group("Abs & Core")), 7)
        self.assertEqual(len(get_exercises_for_group("Chest")), 7)
        self.assertEqual(len(get_exercises_for_group("Back")), 7)
        self.assertEqual(len(get_exercises_for_group("Shoulders")), 7)
        self.assertEqual(len(get_exercises_for_group("Arms")), 7)
        self.assertEqual(len(get_exercises_for_group("Full Body & Mobility")), 7)
        self.assertEqual(len(get_gallery_cards_for_group("Legs")), 9)

        slugs = set()
        for row in EXERCISES:
            name = row[0]
            self.assertIn(name, EXERCISE_METADATA)
            meta = EXERCISE_METADATA[name]
            slugs.add(meta["slug"])

            html_play = exercise_demo_html(name, playing=True)
            html_pause = exercise_demo_html(name, playing=False)
            self.assertIn("▶ Playing", html_play)
            self.assertIn("❚❚ Paused", html_pause)
            self.assertIn("Muscle Impact", html_play)
            self.assertIn("Effect of This Exercise", html_play)
            self.assertNotEqual(html_play, html_pause, f"{name} play/pause should differ")

            # Verify Front & Back muscle heatmap SVG is valid XML and pulses when playing
            m_svg_play = render_muscle_map_svg(
                meta["primary_regions"],
                meta["secondary_regions"],
                meta["stabilizer_regions"],
                playing=True,
                title=name,
            )
            m_root = ET.fromstring(m_svg_play)
            self.assertGreater(
                len(list(m_root.iter("{http://www.w3.org/2000/svg}animate"))),
                0,
                f"{name} muscle heatmap should pulse primary muscles when playing",
            )

            # Verify photorealistic motion asset
            motion_play = render_exercise_motion_svg(name, playing=True)
            motion_pause = render_exercise_motion_svg(name, playing=False)
            if name == "Barbell Squat":
                self.assertIsNone(motion_play)
                self.assertIn("data:image/gif;base64,", html_play)
                self.assertIn("data:image/png;base64,", html_pause)
            else:
                self.assertIsNotNone(motion_play)
                self.assertIsNotNone(motion_pause)
                root_play = ET.fromstring(motion_play)
                root_pause = ET.fromstring(motion_pause)
                anims_play = list(root_play.iter("{http://www.w3.org/2000/svg}animate")) + list(
                    root_play.iter("{http://www.w3.org/2000/svg}animateTransform")
                )
                anims_pause = list(root_pause.iter("{http://www.w3.org/2000/svg}animate")) + list(
                    root_pause.iter("{http://www.w3.org/2000/svg}animateTransform")
                )
                self.assertGreater(len(anims_play), 0, f"{name} must animate when playing")
                self.assertEqual(len(anims_pause), 0, f"{name} must freeze when paused")

        # Verify every single exercise has a unique photorealistic asset slug
        self.assertEqual(len(slugs), 51)


class TestChatbotAndApiSettings(unittest.TestCase):
    def setUp(self):
        app.clear_api_key()

    def test_deprecated_model_upgraded_to_helium(self):
        self.assertEqual(app.normalize_model_name("gemini-2.0-flash"), "gemini-helium")
        self.assertEqual(app.normalize_model_name("gemini-1.5-pro"), "gemini-helium")
        self.assertEqual(app.normalize_model_name("gemini-2.5-flash"), "gemini-helium")
        self.assertEqual(app.normalize_model_name(""), "gemini-helium")
        self.assertEqual(app.normalize_model_name("gemini-4-neon"), "gemini-4-neon")

    def test_content_to_text_handles_structured_blocks(self):
        blocks = [{"type": "text", "text": "Hello "}, {"type": "text", "text": "lifter!"}]
        self.assertEqual(app.content_to_text(blocks), "Hello lifter!")
        self.assertEqual(app.content_to_text({"text": "Single block"}), "Single block")

    def test_api_key_apply_mask_and_env_upsert(self):
        banner, cleared_box = app.apply_api_settings("AIzaSyTestExampleKey123456", "gemini-4-hydrogen", save_to_env=False)
        self.assertEqual(cleared_box, "")
        self.assertIn("Gemini AI Connected", banner)
        self.assertIn("AIza…3456", banner)
        self.assertNotIn("AIzaSyTestExampleKey123456", banner)

        tmp_env = Path(_TEST_TMPDIR.name) / ".env"
        tmp_env.write_text("FITNESS_DB_PATH=custom.db\nMODEL=gemini-2.0-flash\n", encoding="utf-8")
        app._upsert_env_file(tmp_env, {"MODEL": "gemini-helium", "GEMINI_API_KEY": "test_key"})
        text = tmp_env.read_text(encoding="utf-8")
        self.assertIn("FITNESS_DB_PATH=custom.db", text)
        self.assertIn("MODEL=gemini-helium", text)
        self.assertIn("GEMINI_API_KEY=test_key", text)

        banner2, _ = app.clear_api_key()
        self.assertIn("Built-in Local Mode", banner2)

    def test_local_mode_chat_and_db_tools(self):
        # Protein guidance
        res = app.chat("How many grams of protein if I weigh 75 kg?", [])
        self.assertIsInstance(res, str)
        self.assertIn("120–165 g", res)

        # Off-topic refusal
        off = app.chat("Write a poem about stock markets", [])
        self.assertIn("gym training", off.lower())

        # Log workout -> last workout -> progress -> delete
        logged = app.chat("Log workout: Bench Press 3 sets 8 reps 60kg", [])
        self.assertIn("Logged workout", logged)
        self.assertIn("Bench Press", logged)

        last = app.chat("What is my last logged workout?", [])
        self.assertIn("| Exercise | Set | Reps | Weight (kg) |", last)
        self.assertIn("| Bench Press | 1 | 8 | 60 |", last)

        prog = app.chat("Show my progress for Bench Press", [])
        self.assertIn("60 kg", prog)

        # Export PDF
        exported = app.chat("Save 3-day full-body workout as PDF", [])
        self.assertIsInstance(exported, dict)
        self.assertIn("Saved", exported["text"])
        self.assertTrue(os.path.isfile(exported["files"][0]))

        # Delete last workout
        deleted = app.chat("Delete last workout", [])
        self.assertIn("Deleted workout", deleted)

    def test_friendly_gemini_error_formatting(self):
        msg = app._format_gemini_error(RuntimeError("401 API_KEY_INVALID"), "gemini-helium")
        self.assertIn("Gemini API key error", msg)
        msg2 = app._format_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED"), "gemini-helium")
        self.assertIn("rate limit", msg2.lower())


from personal_guide import (  # noqa: E402
    build_nightly_history_rows,
    compute_day_score,
    generate_personal_plan,
    plan_to_markdown_export,
    render_day_plan_html,
    render_nightly_report_html,
    render_plan_overview_html,
    save_day_checkin_and_reload,
)


class TestPersonalGuideTraining(unittest.TestCase):
    def test_generate_plans_for_15_30_45_days_veg_and_nonveg(self):
        # 15-day Lean Veg plan
        lean_plan = generate_personal_plan(
            goal="Lean / Fat Loss (Cut & Tone)",
            diet_type="Vegetarian (Veg)",
            duration_days=15,
            weight_kg=78.0,
            height_cm=176.0,
            age=26,
            level="Intermediate",
            focus_area="Core & Abs",
            report_time="21:00 (9:00 PM)",
        )
        self.assertEqual(len(lean_plan["days"]), 15)
        self.assertEqual(lean_plan["diet_type"], "Vegetarian (Veg)")
        # Ensure vegetarian meals contain no chicken/salmon/turkey
        day1_meals_text = " ".join(m["description"].lower() for m in lean_plan["days"][0]["meals"])
        self.assertNotIn("chicken", day1_meals_text)
        self.assertNotIn("salmon", day1_meals_text)

        # 45-day Bulky Non-Veg plan should have higher calories than Lean plan
        bulky_plan = generate_personal_plan(
            goal="Bulky / Muscle Gain (Hypertrophy Bulk)",
            diet_type="Non-Vegetarian (Non-Veg)",
            duration_days=45,
            weight_kg=78.0,
            height_cm=176.0,
            age=26,
            level="Intermediate",
            focus_area="Upper Body & Chest",
            report_time="22:00 (10:00 PM)",
        )
        self.assertEqual(len(bulky_plan["days"]), 45)
        self.assertGreater(bulky_plan["target_calories"], lean_plan["target_calories"])

        # Save a nightly check-in for Day 1 and verify Planned vs. Achieved report
        day1 = bulky_plan["days"][0]
        refreshed_plan, checkins = save_day_checkin_and_reload(
            day_number=1,
            completed_exercises=day1["exercises"][:4],
            completed_meals=["Breakfast", "Lunch", "Dinner"],
            actual_protein_g=day1["target_protein_g"] - 10,
            actual_calories=day1["target_calories"] - 120,
            actual_water_l=day1["target_water_l"],
            sleep_hours=8.0,
            cardio_minutes=15.0,
            notes="Great push session!",
        )
        self.assertIn(1, checkins)
        score = compute_day_score(day1, checkins[1], refreshed_plan["goal"])
        self.assertTrue(score["logged"])
        self.assertGreater(score["score"], 65)
        self.assertEqual(score["ex_done"], 4)
        self.assertEqual(score["meal_done"], 3)

        overview_html = render_plan_overview_html(refreshed_plan, checkins)
        self.assertIn("45-Day Personal Guide", overview_html)
        day_html = render_day_plan_html(refreshed_plan, 1)
        self.assertIn("Non-Vegetarian", day_html)
        nightly_html = render_nightly_report_html(refreshed_plan, 1, checkins)
        self.assertIn("Nightly Planned vs. Achieved Report", nightly_html)
        self.assertIn("Great push session!", nightly_html)

        rows = build_nightly_history_rows(refreshed_plan, checkins)
        self.assertEqual(len(rows), 45)
        self.assertTrue(rows[0][7].endswith("%"))

        md_export = plan_to_markdown_export(refreshed_plan, checkins, 1)
        self.assertIn("45-Day Personal Guide Plan", md_export)
        pdf_path = app.on_export_personal_plan_pdf(1)
        self.assertTrue(os.path.isfile(pdf_path))


if __name__ == "__main__":
    unittest.main()
