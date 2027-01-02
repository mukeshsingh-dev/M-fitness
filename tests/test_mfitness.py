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
                # Ensure real 2-frame human motion (NO whole-image animateTransform bobbing!)
                self.assertEqual(
                    len(list(root_play.iter("{http://www.w3.org/2000/svg}animateTransform"))),
                    0,
                    f"{name} should use real 2-frame human movement, not image bobbing",
                )
                self.assertEqual(
                    len(list(root_play.iter("{http://www.w3.org/2000/svg}image"))),
                    2,
                    f"{name} should animate between two real human Start+Peak studio frames",
                )
                anims_play = list(root_play.iter("{http://www.w3.org/2000/svg}animate"))
                anims_pause = list(root_pause.iter("{http://www.w3.org/2000/svg}animate"))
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

    def test_multimodal_attachments_image_pdf_and_text(self):
        # Create sample image, PDF, and text workout log in temp dir
        img_path = Path(_TEST_TMPDIR.name) / "meal.png"
        img_path.write_bytes(b"\x89PNG\r\n\x1a\nfakeimg")
        pdf_path = Path(_TEST_TMPDIR.name) / "plan.pdf"
        pdf_path.write_bytes(b"%PDF-1.4 sample")
        txt_path = Path(_TEST_TMPDIR.name) / "log.txt"
        txt_path.write_text("Bench Press: 3x8 at 70kg\nSquat: 4x6 at 100kg", encoding="utf-8")

        text, files = app.extract_message_and_files(
            {"text": "Review my meal and plan", "files": [str(img_path), str(pdf_path), str(txt_path)]}
        )
        self.assertEqual(text, "Review my meal and plan")
        self.assertEqual(len(files), 3)

        hm = app.build_multimodal_human_message(text, files)
        self.assertIsInstance(hm.content, list)
        types = [b.get("type") for b in hm.content]
        self.assertIn("text", types)
        self.assertIn("image", types)
        self.assertIn("file", types)
        combined_text = " ".join(b.get("text", "") for b in hm.content if b.get("type") == "text")
        self.assertIn("Bench Press: 3x8 at 70kg", combined_text)

        # Verify langchain_google_genai converts all blocks into Gemini Parts cleanly
        import langchain_google_genai.chat_models as cm
        parts = cm._convert_to_parts(hm.content)
        mimes = [getattr(p.inline_data, "mime_type", None) for p in parts if p.inline_data]
        self.assertIn("image/png", mimes)
        self.assertIn("application/pdf", mimes)

        # Verify Local Mode handles attachment-only submission gracefully
        local_reply = app.chat({"text": "", "files": [str(img_path), str(txt_path)]}, [])
        self.assertIn("meal.png", local_reply)
        self.assertIn("Bench Press: 3x8 at 70kg", local_reply)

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
        pdf_path = app.on_export_personal_plan_pdf("default", 1)
        self.assertTrue(os.path.isfile(pdf_path))

    def test_multi_user_isolation_and_public_api_lock(self):
        from db_operations import (
            create_workout,
            add_sets,
            get_active_training_plan,
            get_last_workout_with_sets,
            set_current_user_id,
        )

        # User A creates a workout and a 15-day Lean Veg plan
        set_current_user_id("usr_alice")
        w_a = create_workout("2026-12-31", "Alice workout")
        add_sets(w_a, "Barbell Squat", [{"set_number": 1, "reps": 5, "weight": 100.0}])
        generate_personal_plan(
            goal="Lean / Fat Loss (Cut & Tone)",
            diet_type="Vegetarian (Veg)",
            duration_days=15,
            weight_kg=65.0,
            height_cm=168.0,
            age=24,
            level="Beginner",
            focus_area="Legs & Glutes",
            report_time="21:00 (9:00 PM)",
        )

        # User B should NOT see Alice's workout or plan
        set_current_user_id("usr_bob")
        bob_w, _ = get_last_workout_with_sets()
        self.assertIsNone(bob_w)
        self.assertIsNone(get_active_training_plan())

        # User B creates his own 30-day Bulky Non-Veg plan
        generate_personal_plan(
            goal="Bulky / Muscle Gain (Hypertrophy Bulk)",
            diet_type="Non-Vegetarian (Non-Veg)",
            duration_days=30,
            weight_kg=85.0,
            height_cm=182.0,
            age=28,
            level="Intermediate",
            focus_area="Upper Body & Chest",
            report_time="22:00 (10:00 PM)",
        )
        self.assertEqual(get_active_training_plan()["duration_days"], 30)

        # Switch back to Alice -> still sees only her 15-day Veg plan & workout
        set_current_user_id("usr_alice")
        self.assertEqual(get_active_training_plan()["duration_days"], 15)
        alice_w, _ = get_last_workout_with_sets()
        self.assertEqual(alice_w["notes"], "Alice workout")
        set_current_user_id("default")

        # Verify public mode locks server API key against visitor mutation
        old_public = app.IS_PUBLIC_DEPLOY
        try:
            app.IS_PUBLIC_DEPLOY = False
            app.apply_api_settings("AIzaServerSecretKey9999", "gemini-helium", save_to_env=False)
            app.IS_PUBLIC_DEPLOY = True
            banner, _ = app.clear_api_key()
            self.assertIn("locked", banner.lower())
            self.assertEqual(app.get_active_api_key(), "AIzaServerSecretKey9999")
            # Status banner in public mode must never reveal even masked server key
            self.assertNotIn("AIza", app.status_banner_markdown())
            self.assertNotIn("9999", app.status_banner_markdown())
        finally:
            app.IS_PUBLIC_DEPLOY = old_public
            app.clear_api_key()


from auth import (  # noqa: E402
    DEMO_EMAIL,
    DEMO_PASSWORD,
    authenticate_user,
    ensure_demo_user,
    logout_session,
    regenerate_watch_sync_token,
    register_user,
    verify_session_token,
)
from apple_watch import (  # noqa: E402
    build_watch_history_rows,
    compute_readiness_score,
    connect_apple_watch,
    disconnect_apple_watch,
    import_apple_health_file,
    ingest_watch_webhook,
    render_watch_dashboard_html,
    sync_latest_watch_to_personal_guide,
    sync_sample_apple_watch_week,
)
from db_operations import get_health_metrics, get_watch_connection  # noqa: E402


class TestAuthAndAppleWatch(unittest.TestCase):
    def test_register_login_session_logout_and_validation(self):
        # Validation guards
        u_bad, err = register_user("A", "not-an-email", "123", "123")
        self.assertIsNone(u_bad)
        self.assertIsNotNone(err)

        u_mismatch, err = register_user("Mukesh Singh", "mukesh@example.com", "strongpass", "different")
        self.assertIsNone(u_mismatch)
        self.assertIn("match", err.lower())

        # Valid registration
        user, err = register_user("Mukesh Singh", "mukesh@example.com", "strongpass", "strongpass")
        self.assertIsNone(err)
        self.assertIsNotNone(user)
        self.assertTrue(user["session_token"].startswith("mfs_"))
        self.assertTrue(user["watch_sync_token"].startswith("mfw_"))

        # Duplicate email rejected
        dup, dup_err = register_user("Mukesh Two", "mukesh@example.com", "strongpass", "strongpass")
        self.assertIsNone(dup)
        self.assertIn("already exists", dup_err.lower())

        # Wrong password rejected
        bad_auth, bad_err = authenticate_user("mukesh@example.com", "wrongpass")
        self.assertIsNone(bad_auth)
        self.assertIn("invalid", bad_err.lower())

        # Correct login rotates session token and verifies cleanly
        logged_in, ok_err = authenticate_user("mukesh@example.com", "strongpass")
        self.assertIsNone(ok_err)
        verified = verify_session_token(logged_in["session_token"])
        self.assertIsNotNone(verified)
        self.assertEqual(verified["email"], "mukesh@example.com")

        # Sign out invalidates token
        logout_session(logged_in["session_token"])
        self.assertIsNone(verify_session_token(logged_in["session_token"]))

        # Built-in Demo user works for 1-click login
        demo_u = ensure_demo_user()
        self.assertEqual(demo_u["email"], DEMO_EMAIL)
        reauth, rerr = authenticate_user(DEMO_EMAIL, DEMO_PASSWORD)
        self.assertIsNone(rerr)
        self.assertIsNotNone(reauth)

    def test_apple_watch_xml_zip_json_csv_webhook_and_isolation(self):
        import json as _json
        import zipfile as _zipfile

        u1, _ = register_user("Watch User One", "watch1@example.com", "pass1234", "pass1234")
        u2, _ = register_user("Watch User Two", "watch2@example.com", "pass1234", "pass1234")
        assert u1 and u2

        # 1. Sample 7-day watch sync for User 1
        conn = sync_sample_apple_watch_week("Apple Watch Ultra 2", 10000, 7.5, user_id=u1["user_id"])
        self.assertTrue(conn["connected"])
        hist1 = get_health_metrics(limit=10, user_id=u1["user_id"])
        self.assertEqual(len(hist1), 7)
        score, label, _ = compute_readiness_score(hist1[0], 10000, 7.5)
        self.assertGreaterEqual(score, 70)
        dash_html = render_watch_dashboard_html(conn, hist1)
        self.assertIn("Apple Watch Ultra 2", dash_html)
        self.assertIn("Steps", dash_html)
        self.assertIn("Heart Rate", dash_html)
        self.assertIn("Sleep Tracking", dash_html)
        self.assertEqual(len(build_watch_history_rows(hist1)), 7)

        # User 2 must NOT see User 1's watch connection or health metrics
        self.assertFalse(get_watch_connection(u2["user_id"])["connected"])
        self.assertEqual(len(get_health_metrics(limit=10, user_id=u2["user_id"])), 0)

        # 2. Live Apple Shortcuts webhook API (Gradio gr.api handler)
        payload = {
            "date": "2026-12-31",
            "steps": 11450,
            "walking_distance_km": 8.6,
            "walking_minutes": 82,
            "avg_heart_rate": 73,
            "resting_heart_rate": 55,
            "max_heart_rate": 156,
            "sleep_hours": 8.1,
            "sleep_deep_hrs": 1.9,
            "sleep_rem_hrs": 2.0,
            "sleep_core_hrs": 4.2,
            "active_calories": 640,
            "device_name": "Apple Watch Series 10",
        }
        api_res = _json.loads(app.api_apple_watch_sync(u2["watch_sync_token"], _json.dumps(payload)))
        self.assertTrue(api_res["ok"])
        self.assertEqual(api_res["account"], "watch2@example.com")
        hist2 = get_health_metrics(limit=5, user_id=u2["user_id"])
        self.assertEqual(hist2[0]["steps"], 11450)
        self.assertEqual(hist2[0]["resting_heart_rate"], 55.0)
        self.assertEqual(hist2[0]["sleep_hours"], 8.1)

        # Invalid/rotated token rejected
        old_tok = u2["watch_sync_token"]
        new_tok = regenerate_watch_sync_token(u2["id"])
        self.assertNotEqual(old_tok, new_tok)
        bad_res = ingest_watch_webhook(old_tok, payload)
        self.assertFalse(bad_res["ok"])

        # 3. Real Apple Health export.xml inside export.zip parser
        sample_xml = """<?xml version="1.0" encoding="UTF-8"?>
        <HealthData locale="en_US">
          <Record type="HKQuantityTypeIdentifierStepCount" unit="count" value="4200" startDate="2026-12-29 08:00:00 -0800" endDate="2026-12-29 08:45:00 -0800"/>
          <Record type="HKQuantityTypeIdentifierStepCount" unit="count" value="5300" startDate="2026-12-29 17:00:00 -0800" endDate="2026-12-29 17:50:00 -0800"/>
          <Record type="HKQuantityTypeIdentifierDistanceWalkingRunning" unit="km" value="7.1" startDate="2026-12-29 08:00:00 -0800" endDate="2026-12-29 17:50:00 -0800"/>
          <Record type="HKQuantityTypeIdentifierHeartRate" unit="count/min" value="72" startDate="2026-12-29 09:00:00 -0800" endDate="2026-12-29 09:01:00 -0800"/>
          <Record type="HKQuantityTypeIdentifierHeartRate" unit="count/min" value="148" startDate="2026-12-29 17:20:00 -0800" endDate="2026-12-29 17:21:00 -0800"/>
          <Record type="HKQuantityTypeIdentifierRestingHeartRate" unit="count/min" value="56" startDate="2026-12-29 07:00:00 -0800" endDate="2026-12-29 07:05:00 -0800"/>
          <Record type="HKQuantityTypeIdentifierActiveEnergyBurned" unit="kcal" value="530" startDate="2026-12-29 08:00:00 -0800" endDate="2026-12-29 18:00:00 -0800"/>
          <Record type="HKCategoryTypeIdentifierSleepAnalysis" value="HKCategoryValueSleepAnalysisAsleepDeep" startDate="2026-12-29 00:00:00 -0800" endDate="2026-12-29 01:30:00 -0800"/>
          <Record type="HKCategoryTypeIdentifierSleepAnalysis" value="HKCategoryValueSleepAnalysisAsleepREM" startDate="2026-12-29 01:30:00 -0800" endDate="2026-12-29 03:30:00 -0800"/>
          <Record type="HKCategoryTypeIdentifierSleepAnalysis" value="HKCategoryValueSleepAnalysisAsleepCore" startDate="2026-12-29 03:30:00 -0800" endDate="2026-12-29 07:30:00 -0800"/>
        </HealthData>
        """
        zip_path = Path(_TEST_TMPDIR.name) / "apple_health_export.zip"
        with _zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("apple_health_export/export.xml", sample_xml)
        cnt, msg = import_apple_health_file(str(zip_path), user_id=u2["user_id"])
        self.assertEqual(cnt, 1, msg)
        by_date = {r["metric_date"]: r for r in get_health_metrics(limit=10, user_id=u2["user_id"])}
        self.assertIn("2026-12-29", by_date)
        rec = by_date["2026-12-29"]
        self.assertEqual(rec["steps"], 9500)
        self.assertAlmostEqual(rec["walking_distance_km"], 7.1, places=1)
        self.assertEqual(rec["resting_heart_rate"], 56.0)
        self.assertEqual(rec["max_heart_rate"], 148.0)
        self.assertAlmostEqual(rec["sleep_hours"], 7.5, places=1)
        self.assertAlmostEqual(rec["sleep_deep_hrs"], 1.5, places=1)
        self.assertAlmostEqual(rec["sleep_rem_hrs"], 2.0, places=1)

        # 4. Sync Apple Watch sleep & walking into Personal Guide check-in
        from db_operations import set_current_user_id as _set_uid
        _set_uid(u1["user_id"])
        generate_personal_plan(
            goal="Lean / Fat Loss (Cut & Tone)",
            diet_type="Vegetarian (Veg)",
            duration_days=15,
            weight_kg=74.0,
            height_cm=175.0,
            age=26,
            level="Intermediate",
            focus_area="Core & Abs",
            report_time="21:00 (9:00 PM)",
        )
        sync_msg = sync_latest_watch_to_personal_guide(u1["user_id"])
        self.assertIn("Synced Apple Watch", sync_msg)

        # 5. Live Bluetooth Heart Rate session save + Connection Banner
        from apple_watch import render_watch_connection_banner_html
        ble_out = app.on_save_ble_hr_session(
            u1["session_token"],
            u1["user_id"],
            _json.dumps({"ok": True, "device": "HeartCast Apple Watch", "avg_hr": 76.5, "min_hr": 57.0, "max_hr": 144.0, "samples": 18}),
        )
        self.assertIn("APPLE WATCH CONNECTED", ble_out[1])
        self.assertIn("HeartCast Apple Watch", ble_out[3])
        banner_html = render_watch_connection_banner_html(get_watch_connection(u1["user_id"]), u1["watch_sync_token"], "https://demo.gradio.live")
        self.assertIn("https://demo.gradio.live/gradio_api/call/apple_watch_sync", banner_html)

        # 6. Disconnect preserves history
        disc = disconnect_apple_watch(u1["user_id"])
        self.assertFalse(disc["connected"])
        self.assertEqual(len(get_health_metrics(limit=10, user_id=u1["user_id"])), 7)
        _set_uid("default")


if __name__ == "__main__":
    unittest.main()
