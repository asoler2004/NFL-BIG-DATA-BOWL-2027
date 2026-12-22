import unittest

import numpy as np
import pandas as pd

import nfl_data as nd


class MovementTranslationMetricTests(unittest.TestCase):
    def test_position_z_scores_and_size_explosiveness_features(self):
        players = pd.DataFrame(
            {
                "position": ["EDGE", "EDGE", "RB", "RB"],
                "weight": [250.0, 300.0, 200.0, 220.0],
                "trk40_vmax": [20.0, 24.0, 19.0, 21.0],
                "trk40_amax": [6.0, 10.0, 5.0, 7.0],
            }
        )

        result = nd.add_size_explosiveness_features(
            nd.add_position_z_scores(players, ["weight", "trk40_vmax", "trk40_amax"])
        )

        self.assertAlmostEqual(result.loc[0, "weight_z"], -1.0)
        self.assertAlmostEqual(result.loc[1, "trk40_vmax_z"], 1.0)
        self.assertAlmostEqual(result.loc[0, "peak_momentum"], 250 * 0.45359237 * 20 * 0.9144)
        self.assertAlmostEqual(result.loc[1, "peak_force_proxy_n"], 300 * 0.45359237 * 10 * 0.9144)

    def test_summarize_tracking_adds_drill_family_specific_features(self):
        attempts = pd.DataFrame(
            {
                "nfl_id": [101, 202, 303, 404],
                "drill_type": ["SKILL_DRILLS_WR", "SKILL_DRILLS_DB", "SKILL_DRILLS_OL", "FORTY_YARD_DASH"],
                "drill_name": ["CURL_ROUTE_RIGHT", "W_DRILL", "PASS_RUSH_DRILL", "FORTY_YARD_DASH"],
                "attempt": [1, 1, 1, 1],
                "max_speed": [8.0, 7.0, 6.0, 20.0],
                "min_speed": [1.0, 1.0, 0.5, 1.0],
                "mean_speed": [4.0, 4.0, 3.0, 12.0],
                "max_accel": [4.0, 3.0, 5.0, 6.0],
                "min_accel": [-2.0, -3.0, -1.0, 0.0],
                "mean_accel": [0.5, 0.4, 0.8, 2.0],
                "mean_jerk": [1.0, 1.2, 0.8, 0.5],
                "max_abs_jerk": [4.0, 5.0, 3.0, 2.0],
                "max_angle": [90.0, 120.0, 30.0, 10.0],
                "total_dist": [30.0, 25.0, 15.0, 40.0],
                "duration": [4.0, 3.0, 2.0, 5.0],
                "first_half_second_max_accel": [2.0, 1.5, 4.0, 5.0],
                "final_quarter_mean_speed": [4.0, 3.0, 2.5, 18.0],
                "sharp_turn_count": [3, 4, 1, 0],
                "mean_turn_speed": [5.0, 4.0, 2.0, np.nan],
                "path_efficiency": [0.5, 0.4, 0.8, 1.0],
            }
        )

        result = nd.summarize_tracking(attempts).set_index("nfl_id")

        self.assertEqual(result.loc[101, "route_direction_change_count"], 3)
        self.assertAlmostEqual(result.loc[101, "route_turn_speed_retention"], 5 / 8)
        self.assertEqual(result.loc[202, "agility_direction_change_count"], 4)
        self.assertEqual(result.loc[303, "trench_first_step_accel"], 4.0)
        self.assertEqual(result.loc[404, "sprint_first_half_second_accel"], 5.0)
        self.assertAlmostEqual(result.loc[404, "sprint_speed_retention"], 18 / 20)
        self.assertTrue(pd.isna(result.loc[303, "route_direction_change_count"]))

    def test_cox_player_index_maps_nfl_id_to_fit_frame_index(self):
        fit_frame = pd.DataFrame(
            {"x": [0.1, 0.2]},
            index=[nd.cox_player_index(208), nd.cox_player_index(209)],
        )

        self.assertIn(nd.cox_player_index(208), fit_frame.index)
        self.assertIn(nd.cox_player_index(209), fit_frame.index)

    def test_build_cox_fit_frame_assigns_duration_event_and_strata_without_nans(self):
        covariates = pd.DataFrame(
            {"x": [0.1, 0.2, 0.3]},
            index=["player_101", "player_202", "player_303"],
        )

        result = nd.build_cox_fit_frame(
            covariates,
            duration=[10, 20, 15],
            event=[1, 0, 1],
            strata=["WR", "DB", "WR"],
        )

        self.assertTrue(result[["T", "event", "pos_group"]].notna().all().all())
        self.assertEqual(result["T"].tolist(), [10.0, 20.0, 15.0])
        self.assertEqual(result["event"].tolist(), [1, 0, 1])
    def test_cox_concordance_can_be_limited_to_strata(self):
        result = nd.cox_concordance_index(
            duration=[1, 2, 1, 2],
            event=[1, 0, 1, 0],
            risk_score=[0, 1, 0, 1],
            strata=["A", "A", "B", "B"],
        )

        self.assertEqual(result, 0.0)

    def test_summarize_participation_marks_dropout_and_censoring(self):
        weeks = pd.DataFrame(
            {
                "nfl_id": [101, 101, 101, 101, 202],
                "season": [2023, 2023, 2024, 2024, 2025],
                "season_type": ["REG", "REG", "REG", "POST", "REG"],
                "week": [2, 5, 1, 1, 8],
            }
        )

        result = nd.summarize_participation(weeks).set_index("nfl_id")

        self.assertEqual(result.loc[101, "event"], 1)
        self.assertEqual(result.loc[101, "duration_weeks"], 40)
        self.assertEqual(result.loc[101, "last_season_type"], "POST")
        self.assertEqual(
            result.loc[101, "participation_history"],
            "2023 REG: 2,5; 2024 REG: 1; 2024 POST: 1",
        )
        self.assertEqual(result.loc[202, "event"], 0)
        self.assertEqual(result.loc[202, "duration_weeks"], 1)

    def test_team_game_duration_counts_distinct_team_games_since_draft(self):
        team_games = pd.DataFrame(
            {
                "nfl_id": [101, 101, 101, 101, 202],
                "season": [2023, 2023, 2024, 2024, 2024],
                "season_type": ["REG", "REG", "REG", "POST", "REG"],
                "week": [1, 2, 1, 1, 1],
                "game_id": [1, 2, 3, 4, 9],
            }
        )

        result = nd.team_game_duration(
            nfl_id=101,
            end_season=2024,
            end_week=1,
            draft_year=2023,
            team_games=team_games,
            end_season_type="REG",
        )

        self.assertEqual(result, 3)

    def test_summarize_tracked_snap_milestones_uses_first_threshold_week(self):
        game_plays = pd.DataFrame(
            {
                "nfl_id": [101, 101, 101, 202],
                "game_id": [1, 2, 3, 4],
                "play_id": [10, 20, 30, 40],
                "season": [2023, 2023, 2024, 2024],
                "season_type": ["REG", "REG", "REG", "REG"],
                "week": [1, 2, 1, 10],
                "has_ball_snap": [True, False, True, False],
            }
        )

        result = nd.summarize_tracked_snap_milestones(game_plays, threshold=2).set_index("nfl_id")

        self.assertEqual(result.loc[101, "event"], 1)
        self.assertEqual(result.loc[101, "event_season"], 2024)
        self.assertEqual(result.loc[101, "event_week"], 1)
        self.assertEqual(result.loc[101, "tracked_snap_events"], 2)
        self.assertEqual(result.loc[101, "duration_weeks"], 23)
        self.assertEqual(result.loc[202, "event"], 0)

    def test_tracked_snap_recurrent_intervals_create_repeated_events_and_censoring(self):
        game_plays = pd.DataFrame(
            {
                "nfl_id": [101, 101, 101, 101, 101, 202, 202],
                "game_id": [1, 1, 2, 2, 2, 1, 2],
                "play_id": [1, 2, 1, 2, 3, 1, 1],
                "season": [2024] * 7,
                "season_type": ["REG"] * 7,
                "week": [1, 1, 2, 2, 2, 1, 2],
                "has_ball_snap": [True, True, True, True, True, True, False],
            }
        )
        team_games = pd.DataFrame(
            {
                "nfl_id": [101, 101, 202, 202],
                "game_id": [1, 2, 1, 2],
                "season": [2024] * 4,
                "season_type": ["REG"] * 4,
                "week": [1, 2, 1, 2],
            }
        )

        intervals, snap_width, max_snaps = nd.tracked_snap_recurrent_intervals(
            game_plays, team_games, {101: 2024, 202: 2024}, k=3
        )

        self.assertEqual(snap_width, 2)
        self.assertEqual(max_snaps, 5)
        player_intervals = intervals[intervals["nfl_id"] == 101]
        self.assertEqual(player_intervals["event"].tolist(), [1, 1, 1])
        self.assertTrue((player_intervals["stop"] > player_intervals["start"]).all())
        censored_intervals = intervals[intervals["nfl_id"] == 202]
        self.assertEqual(censored_intervals["event"].tolist(), [0])

    def test_game_tracking_summary_aggregates_player_play_metrics(self):
        play_metrics = pd.DataFrame(
            {
                "nfl_id": [101, 101, 101, 202],
                "game_id": [1, 1, 2, 2],
                "play_id": [10, 11, 20, 30],
                "max_speed": [8.0, 10.0, 12.0, 9.0],
                "min_speed": [1.0, 0.0, 2.0, 1.0],
                "mean_speed": [4.0, 5.0, 8.0, 6.0],
                "max_accel": [2.0, 3.0, 4.0, 2.5],
                "min_accel": [-1.0, -2.0, -1.5, -1.0],
                "mean_accel": [0.5, 0.6, 0.7, 0.4],
                "mean_jerk": [1.0, 2.0, 3.0, 0.5],
                "max_abs_jerk": [4.0, 5.0, 6.0, 1.0],
                "max_angle": [30.0, 45.0, 60.0, 35.0],
                "play_distance": [20.0, 25.0, 30.0, 22.0],
            }
        )

        result = nd.summarize_game_tracking(play_metrics).set_index("nfl_id")

        self.assertEqual(result.loc[101, "game_max_speed"], 12.0)
        self.assertAlmostEqual(result.loc[101, "game_mean_speed"], (4 + 5 + 8) / 3)
        self.assertEqual(result.loc[101, "game_min_speed"], 0.0)
        self.assertEqual(result.loc[101, "game_max_accel"], 4.0)
        self.assertAlmostEqual(result.loc[101, "game_mean_accel"], (0.5 + 0.6 + 0.7) / 3)
        self.assertEqual(result.loc[101, "game_min_accel"], -2.0)
        self.assertAlmostEqual(result.loc[101, "game_mean_jerk"], 2.0)
        self.assertEqual(result.loc[101, "game_max_abs_jerk"], 6.0)
        self.assertEqual(result.loc[101, "game_max_angle"], 60.0)
        self.assertEqual(result.loc[101, "game_max_play_distance"], 30.0)
        self.assertAlmostEqual(result.loc[101, "game_mean_play_distance"], 25.0)
        self.assertEqual(result.loc[101, "game_tracking_games"], 2)
        self.assertEqual(result.loc[101, "game_tracking_plays"], 3)

    def test_prepare_master_adds_requested_combine_ratios(self):
        df = pd.DataFrame(
            {
                "nfl_id": [101],
                "display_name": ["Test Player"],
                "draft_year": [2025],
                "position": ["WR"],
                "birth_date": ["2002-01-01"],
                "college_name": ["Test U"],
                "college_conference": ["Test Conference"],
                "draft_round": [1],
                "draft_pick_within_round": [1],
                "draft_overall_pick": [1],
                "combine_position": ["WR"],
                "height": [72.0],
                "weight": [180.0],
                "hand_size": [9.0],
                "arm_length": [30.0],
                "wing_span": [74.0],
                "ten_yd_split": [1.55],
                "forty": [4.5],
                "vertical": [36.0],
                "broad_jump": [120.0],
                "three_cone": [6.8],
                "short_shuttle": [4.2],
                "bench_reps": [12],
                "trk40_vmax": [21.0],
            }
        )

        result = nd.prepare_master(df).iloc[0]

        self.assertAlmostEqual(result["bmi"], 180 * 703 / 72**2)
        self.assertAlmostEqual(result["height_weight_ratio"], 72 / 180)
        self.assertAlmostEqual(result["ape_index"], 74 / 72)
        self.assertAlmostEqual(result["hand_arm_ratio"], 9 / 30)

    def test_forty_features_use_circular_turn_angle_and_tracking_summaries(self):
        frames = pd.DataFrame(
            {
                "time": pd.date_range("2025-01-01", periods=10, freq="100ms"),
                "s": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
                "a": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                "dis": [1.0] * 10,
                "dir": [359, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            }
        )

        result = nd._one_forty(frames)

        self.assertIsNotNone(result)
        self.assertAlmostEqual(result["trk40_max_angle"], 2.0)
        self.assertAlmostEqual(result["trk40_mean_speed"], frames["s"].mean())
        self.assertAlmostEqual(result["trk40_mean_accel"], frames["a"].mean())
        self.assertAlmostEqual(result["trk40_min_speed"], frames["s"].min())
        self.assertAlmostEqual(result["trk40_min_accel"], frames["a"].min())
        self.assertAlmostEqual(result["trk40_mean_jerk"], 1.0)
        self.assertAlmostEqual(result["trk40_max_abs_jerk"], 1.0)

    def test_metric_ranks_faster_skill_players_higher(self):
        df = pd.DataFrame(
            {
                "position": ["WR", "WR", "DB", "DB"],
                "pos_group": ["WR", "WR", "DB", "DB"],
                "trk40_vmax": [22.0, 18.5, 21.0, 19.8],
                "three_cone": [6.4, 7.1, 6.8, 7.2],
                "short_shuttle": [4.1, 4.7, 4.3, 4.9],
                "success_index": [80.0, 40.0, 72.0, 30.0],
            }
        )

        result = nd.movement_translation_index(df, focus="skill")

        self.assertEqual(len(result), len(df))
        self.assertTrue(result.iloc[0] > result.iloc[1])
        self.assertTrue(result.iloc[2] > result.iloc[3])
        self.assertTrue(result.notna().all())
        self.assertTrue((0 <= result).all() and (result <= 100).all())

    def test_prepare_game_tracking_frames_adds_play_key_and_elapsed_time(self):
        df = pd.DataFrame(
            {
                "nfl_id": [101, 101, 101, 101],
                "game_id": [91, 91, 92, 92],
                "play_id": [100, 100, 200, 200],
                "time": pd.to_datetime([
                    "2024-01-01 00:00:02",
                    "2024-01-01 00:00:01",
                    "2024-01-02 00:00:05",
                    "2024-01-02 00:00:04",
                ]),
                "x": [10.0, 8.0, 11.0, 9.0],
                "y": [5.0, 4.0, 6.0, 5.0],
                "s": [3.0, 2.0, 4.0, 3.0],
                "a": [0.5, 0.4, 0.8, 0.7],
                "dis": [1.0, 0.5, 2.5, 1.5],
                "o": [120.0, 90.0, 180.0, 150.0],
                "dir": [45.0, 50.0, 110.0, 100.0],
                "event": ["ball_snap", "run", "ball_snap", "run"],
            }
        )

        result = nd.prepare_game_tracking_frames(df)

        self.assertIn("play_key", result.columns)
        self.assertEqual(result["play_key"].nunique(), 2)
        self.assertTrue((result["t"] >= 0).all())
        self.assertTrue(result.sort_values(["game_id", "play_id", "time"]).equals(result))
        first_play = result[result["game_id"] == 91]
        self.assertEqual(first_play["distance"].tolist(), [0.5, 1.5])
        self.assertEqual(first_play["jerk"].tolist(), [0.1, 0.1])

    def test_add_jerk_uses_elapsed_time_and_resets_at_track_boundaries(self):
        frames = pd.DataFrame(
            {
                "track": ["a", "a", "a", "b", "b", "b"],
                "t": [0.0, 1.0, 3.0, 0.0, 0.5, 1.5],
                "a": [0.0, 2.0, 6.0, 10.0, 9.0, 7.0],
            }
        )

        result = nd.add_jerk(frames, ["track"])

        self.assertEqual(result.loc[:2, "jerk"].tolist(), [2.0, 2.0, 2.0])
        self.assertEqual(result.loc[3:, "jerk"].tolist(), [-2.0, -2.0, -2.0])

    def test_spectrum_features_find_known_frequency(self):
        sample_rate = 10
        times = pd.Series(np.arange(40) / sample_rate)
        values = pd.Series(np.sin(2 * np.pi * times))

        spectrum = nd.spectrum_for_series(times, values)

        self.assertFalse(spectrum.empty)
        peak_frequency = spectrum.loc[spectrum["power"].idxmax(), "frequency_hz"]
        self.assertAlmostEqual(peak_frequency, 1.0)

    def test_cut_event_uses_coordinate_kinematics_and_mass_for_energy(self):
        times = np.arange(0, 1.001, 0.01)
        speed = 15 - 7 * np.exp(-((times - 0.5) / 0.08) ** 2)
        angular_velocity = 2.5 * np.exp(-((times - 0.5) / 0.08) ** 2)
        heading = np.cumsum(angular_velocity) * (times[1] - times[0])
        x = np.cumsum(speed * np.cos(heading)) * (times[1] - times[0])
        y = np.cumsum(speed * np.sin(heading)) * (times[1] - times[0])
        frames = pd.DataFrame({
            "t": times,
            "x": x,
            "y": y,
            "combine_weight": 200,
        })

        events = nd.cut_events_for_track(frames)

        self.assertEqual(len(events), 1)
        event = events.iloc[0]
        self.assertAlmostEqual(event["apex_time"], 0.5, delta=0.03)
        self.assertGreater(event["angular_speed_rad_s"], 0)
        self.assertLess(event["ke_decay_ratio"], 0.5)
        self.assertAlmostEqual(
            event["entry_ke_j"],
            0.5 * (200 * 0.45359237) * event["entry_speed_m_s"] ** 2,
        )
        self.assertLess(event["peak_braking_m_s2"], 0)
        self.assertGreater(event["reacceleration_burst_m_s2"], 0)
        self.assertGreater(event["turn_efficiency_s"], 0)

    def test_cox_metrics_rank_early_events_and_score_checkpoints(self):
        concordance = nd.cox_concordance_index(
            [1, 2, 3], [1, 1, 1], [3, 2, 1]
        )
        checkpoint = nd.cox_checkpoint_metrics(
            [1, 2, 4, 5], [1, 1, 0, 1], [0.8, 0.7, 0.2, 0.3], 3
        )

        self.assertEqual(concordance, 1.0)
        self.assertEqual(checkpoint["n_known"], 4)
        self.assertEqual(checkpoint["n_events"], 2)
        self.assertEqual(checkpoint["auc"], 1.0)
        self.assertAlmostEqual(checkpoint["brier"], 0.065)


if __name__ == "__main__":
    unittest.main()
