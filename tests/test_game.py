import chess
import cv2
import numpy as np
import pytest

from chessbot.game import BoardNotFound, GameSession
from chessbot.vision.position import board_to_grid, start_grid
from fakes import (
    FakeBook,
    FakeCapturer,
    FakeEngine,
    FakeMouse,
    FakeRecognizer,
    SequenceCapturer,
    SequenceRecognizer,
)
from helpers import occupied_squares, render_fake_board


def make_session(grid, turn_arg=None, confidence=0.99, confirm=None, engine=None):
    prompts = []

    def recording_confirm(prompt):
        prompts.append(prompt)
        return confirm if confirm is not None else "w"

    session = GameSession(
        capturer=FakeCapturer(np.zeros((512, 512, 3), np.uint8)),
        engine=engine or FakeEngine(["e2e4"]),
        book=FakeBook(),
        recognizer=FakeRecognizer(grid, confidence),
        mouse=FakeMouse(),
        turn_arg=turn_arg,
        confirm=recording_confirm,
        log=lambda *a: None,
    )
    session.region = (0, 0, 512, 512)
    return session, prompts


def test_read_position_startpos_needs_no_prompt():
    session, prompts = make_session(start_grid(True))
    board, white_at_bottom = session.read_position()
    assert board.fen() == chess.STARTING_FEN
    assert white_at_bottom is True
    assert prompts == []


def test_read_position_respects_white_at_bottom_override():
    # Aunque las piezas parezcan blancas abajo, si el usuario eligió Negras se respeta.
    grid = [["empty"] * 8 for _ in range(8)]
    grid[7][4] = "wK"
    grid[0][4] = "bK"
    session, _ = make_session(grid, turn_arg="my_turn")
    session._white_at_bottom_override = False
    board, white_at_bottom = session.read_position()
    assert white_at_bottom is False
    assert board.turn == chess.BLACK


def test_read_position_startpos_black_perspective():
    session, _ = make_session(start_grid(False))
    board, white_at_bottom = session.read_position()
    assert board.fen() == chess.STARTING_FEN
    assert white_at_bottom is False


def test_read_position_midgame_uses_turn_arg():
    ref = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3")
    session, prompts = make_session(board_to_grid(ref, True), turn_arg=chess.WHITE)
    board, _ = session.read_position()
    assert board.board_fen() == ref.board_fen()
    assert board.turn == chess.WHITE
    assert prompts == []


def test_read_position_midgame_infers_turn_without_prompt():
    ref = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 0 3")
    session, prompts = make_session(board_to_grid(ref, True))
    board, _ = session.read_position()
    assert board.turn == chess.WHITE  # mismo número de piezas movidas por bando
    assert prompts == []

    opp_session, _ = make_session(board_to_grid(ref, True), turn_arg="opponent_turn")
    opp_board, _ = opp_session.read_position()
    assert opp_board.turn == chess.BLACK


def test_read_position_low_confidence_asks_confirmation():
    session, prompts = make_session(start_grid(True), confidence=0.5, confirm="y")
    session.read_position()
    assert any("Continue" in p for p in prompts)


def test_read_position_low_confidence_names_squares():
    session, prompts = make_session(start_grid(True), confidence=0.5, confirm="y")
    logs = []
    session.log = lambda *a: logs.append(" ".join(str(x) for x in a))
    session.read_position()
    text = "\n".join(logs)
    assert "64 square" in text
    assert "a1=0.50" in text


def test_read_position_low_confidence_abort():
    session, prompts = make_session(start_grid(True), confidence=0.5, confirm="n")
    with pytest.raises(SystemExit):
        session.read_position()


def test_locate_raises_after_attempts():
    session, _ = make_session(start_grid(True))
    with pytest.raises(BoardNotFound):
        session.locate(attempts=2, wait=0.0)


def test_choose_move_prefers_book():
    session, _ = make_session(start_grid(True), engine=FakeEngine(["d2d4"]))
    session.book = FakeBook("e2e4")
    move, top_moves, eval_score, eval_text = session._choose_move(chess.Board(), total_moves=0)
    assert move == "e2e4"
    assert top_moves == ["e2e4"]
    assert eval_score == 0.0
    assert eval_text == ""


def test_choose_move_uses_engine_when_book_empty():
    engine = FakeEngine(["d2d4"])
    session, _ = make_session(start_grid(True), engine=engine)
    move, top_moves, eval_score, eval_text = session._choose_move(chess.Board(), total_moves=0)
    assert move == "d2d4"
    assert top_moves == ["d2d4"]
    assert engine.calls[0]["move_time"] == 2.0


def test_choose_move_skips_engine_on_invalid_position():
    engine = FakeEngine(["d2d4"])
    session, _ = make_session(start_grid(True), engine=engine)
    board = chess.Board("4k3/8/8/8/8/8/4q3/4K3 b - - 0 1")  # blancas en jaque y mueven negras
    assert session._choose_move(board, total_moves=0)[0] == ""
    assert engine.calls == []


def test_choose_move_timing_engine_mode_caps_movetime():
    engine = FakeEngine(["d2d4"])
    session, _ = make_session(start_grid(True), engine=engine)
    session.timing_mode = "engine"
    session.timing_window = (0.0, 0.0)
    session._choose_move(chess.Board(), total_moves=6)
    assert engine.calls[0]["move_time"] == 0.0


def _grid_missing_white_king():
    grid = [row[:] for row in start_grid(True)]
    grid[7][4] = "empty"  # e1, where the white king starts
    return grid


def test_resync_retries_past_invalid_grid(monkeypatch):
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    good_grid = start_grid(True)
    session, _ = make_session(good_grid)
    session.recognizer = SequenceRecognizer(
        [(_grid_missing_white_king(), 0.99), (good_grid, 0.99)]
    )
    board = session._resync()
    assert board.board_fen() == chess.Board().board_fen()


def test_resync_raises_after_exhausting_attempts(monkeypatch):
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    session, _ = make_session(start_grid(True))
    session.recognizer = SequenceRecognizer([(_grid_missing_white_king(), 0.99)])
    with pytest.raises(RuntimeError):
        session._resync()


def test_resync_adopts_best_effort_read_above_soft_floor(monkeypatch):
    """A persistent single low-confidence square must not kill the game: after
    exhausting attempts, a valid read above the soft floor is adopted."""
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    session, _ = make_session(start_grid(True))
    session.recognizer = SequenceRecognizer([(start_grid(True), 0.85)])
    board = session._resync(attempts=3)
    assert board.board_fen() == chess.Board().board_fen()


def test_resync_never_adopts_below_soft_floor(monkeypatch):
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    session, _ = make_session(start_grid(True))
    session.recognizer = SequenceRecognizer([(start_grid(True), 0.5)])
    with pytest.raises(RuntimeError):
        session._resync(attempts=3)


def test_await_opponent_rejects_ambiguous_candidates(monkeypatch):
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    monkeypatch.setattr(
        "chessbot.game.move_detect.find_candidate_moves",
        lambda *a, **k: ["a1a2", "a1a3"],
    )
    session, _ = make_session(start_grid(True))
    session.capturer = FakeCapturer(np.full((512, 512, 3), 200, np.uint8))
    old = np.full((512, 512), 50, np.uint8)
    result = session._await_opponent(chess.Board(), old)
    assert result[0] == "resync"


# --- FIX 1 (I1): resync must not blindly adopt turn when placement is unchanged ---


def test_adopt_resync_keeps_current_board_when_placement_matches():
    session, _ = make_session(start_grid(True))
    current = chess.Board()  # turn == WHITE
    resynced = chess.Board()
    resynced.turn = chess.BLACK  # same placement, but a false-positive flipped turn
    result = session._adopt_resync(current, resynced)
    assert result is current
    assert result.turn == chess.WHITE


def test_adopt_resync_uses_resynced_board_when_placement_differs():
    session, _ = make_session(start_grid(True))
    current = chess.Board()
    resynced = chess.Board()
    resynced.push(chess.Move.from_uci("e2e4"))
    result = session._adopt_resync(current, resynced)
    assert result.board_fen() == resynced.board_fen()
    # La jugada se explica con e2e4: el turno pasa a negras, no queda en blancas.
    assert result.turn == chess.BLACK
    assert result.peek() == chess.Move.from_uci("e2e4")


def test_adopt_resync_two_plies_keeps_turn():
    session, _ = make_session(start_grid(True))
    current = chess.Board()
    resynced = chess.Board()
    resynced.push_uci("e2e4")
    resynced.push_uci("e7e5")
    result = session._adopt_resync(current, resynced)
    assert result.board_fen() == resynced.board_fen()
    assert result.turn == chess.WHITE


def test_adopt_resync_ignores_small_misread():
    """Una lectura con una pieza mal reconocida no debe cambiar el turno ni la posición."""
    session, _ = make_session(start_grid(True))
    current = chess.Board()
    current.push_uci("e2e4")  # turno de negras (rival)
    misread = current.copy()
    misread.set_piece_at(chess.D1, chess.Piece.from_symbol("K"))  # dama leída como rey
    misread.remove_piece_at(chess.E1)
    result = session._adopt_resync(current, misread)
    assert result is current
    assert result.turn == chess.BLACK


def test_adopt_resync_does_not_hand_turn_to_us_while_opponent_thinks():
    """Bug reportado: sugería jugadas cuando el rival todavía no había movido."""
    session, _ = make_session(start_grid(True))
    current = chess.Board()
    current.push_uci("e2e4")  # ya jugamos, ahora piensa el rival (negras)
    resynced = current.copy()
    resynced.turn = chess.WHITE  # relectura que asume "es mi turno"
    result = session._adopt_resync(current, resynced)
    assert result.turn == chess.BLACK


# --- FIX 2 (I3): periodic recognizer check during the first _await_opponent loop ---


def test_await_opponent_periodic_recognizer_check_detects_drift(monkeypatch):
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    board = chess.Board()
    start_frame = cv2.cvtColor(render_fake_board(occupied_squares(board)), cv2.COLOR_GRAY2BGR)

    drifted = chess.Board()
    drifted.push(chess.Move.from_uci("e2e4"))

    session, _ = make_session(start_grid(True))
    session.RECOGNIZER_CHECK_INTERVAL = 3
    session.capturer = FakeCapturer(start_frame)
    session.recognizer = FakeRecognizer(board_to_grid(drifted, True), 0.99)

    old = cv2.cvtColor(start_frame, cv2.COLOR_BGR2GRAY)
    result = session._await_opponent(board, old)
    assert result[0] == "resync"


def test_await_opponent_periodic_recognizer_check_matching_grid_no_spurious_resync(monkeypatch):
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    board = chess.Board()
    start_frame = cv2.cvtColor(render_fake_board(occupied_squares(board)), cv2.COLOR_GRAY2BGR)

    after = chess.Board()
    after.push_uci("e2e4")
    after_frame = cv2.cvtColor(render_fake_board(occupied_squares(after)), cv2.COLOR_GRAY2BGR)

    session, _ = make_session(start_grid(True))
    session.RECOGNIZER_CHECK_INTERVAL = 3
    # Enough static frames for a couple of periodic checks (grid matches, so no
    # resync fires) before the frame changes to reflect a real move.
    session.capturer = SequenceCapturer([start_frame] * 5 + [after_frame] * 2)
    session.recognizer = FakeRecognizer(start_grid(True), 0.99)

    old = cv2.cvtColor(start_frame, cv2.COLOR_BGR2GRAY)
    result = session._await_opponent(board, old)
    assert result[0] == "move"
    assert result[1] == "e2e4"


def test_await_opponent_ignores_mid_drag_intermediate_square(monkeypatch):
    """Arrastrar d2->d4 pasando brevemente por d3 no debe registrar d2d3."""
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    board = chess.Board()
    start_frame = cv2.cvtColor(render_fake_board(occupied_squares(board)), cv2.COLOR_GRAY2BGR)

    mid_drag = chess.Board()
    mid_drag.push_uci("d2d3")
    mid_frame = cv2.cvtColor(render_fake_board(occupied_squares(mid_drag)), cv2.COLOR_GRAY2BGR)

    final_board = chess.Board()
    final_board.push_uci("d2d4")
    final_frame = cv2.cvtColor(render_fake_board(occupied_squares(final_board)), cv2.COLOR_GRAY2BGR)

    session, _ = make_session(start_grid(True))
    session.MOVE_SETTLE_TICKS = 4
    # 2 frames on d3 (less than settle window), then settled on d4
    session.capturer = SequenceCapturer([mid_frame] * 2 + [final_frame] * 10)

    old = cv2.cvtColor(start_frame, cv2.COLOR_BGR2GRAY)
    result = session._await_opponent(board, old)
    assert result[0] == "move"
    assert result[1] == "d2d4"


def test_adopt_resync_corrects_misdetected_last_move():
    """Si la última jugada se registró a medio arrastre (d2d3) pero en pantalla es d2d4, se corrige."""
    session, _ = make_session(start_grid(True))
    current = chess.Board()
    current.push_uci("d2d3")  # registrada por error

    real = chess.Board()
    real.push_uci("d2d4")

    result = session._adopt_resync(current, real)
    assert result.board_fen() == real.board_fen()
    assert result.turn == chess.BLACK
    assert result.peek() == chess.Move.from_uci("d2d4")


def test_adopt_resync_corrects_last_move_plus_opponent_reply():
    session, _ = make_session(start_grid(True))
    current = chess.Board()
    current.push_uci("d2d3")  # registrada por error

    real = chess.Board()
    real.push_uci("d2d4")
    real.push_uci("e7e6")

    result = session._adopt_resync(current, real)
    assert result.board_fen() == real.board_fen()
    assert result.turn == chess.WHITE


def test_adopt_resync_heals_inverted_turn_on_opposite_side_move():
    """Si el turno quedó invertido y el bando real mueve, el resync corrige el turno."""
    session, _ = make_session(start_grid(True))
    current = chess.Board()
    current.turn = chess.BLACK  # turno invertido (en realidad movían blancas)

    after_white = chess.Board()
    after_white.push_uci("e2e4")

    result = session._adopt_resync(current, after_white)
    assert result.board_fen() == after_white.board_fen()
    assert result.turn == chess.BLACK


def test_adopt_resync_adopts_new_game_even_with_small_diff():
    session, _ = make_session(start_grid(True))
    current = chess.Board()
    current.push_uci("e2e4")  # solo 2 casillas distintas a la posición inicial

    fresh = chess.Board()
    result = session._adopt_resync(current, fresh)
    assert result.board_fen() == chess.STARTING_BOARD_FEN
    assert result.turn == chess.WHITE


def test_adopt_resync_adopts_persistent_small_diff_on_second_read():
    session, _ = make_session(start_grid(True))
    current = chess.Board("4k3/8/8/8/8/8/4P3/4K3 b - - 0 1")
    drifted = chess.Board("4k3/8/8/4P3/8/8/8/4K3 b - - 0 1")  # peón en e5 (no es 1 jugada legal)

    first = session._adopt_resync(current, drifted)
    assert first is current  # 1ª lectura se ignora por prudencia

    second = session._adopt_resync(current, drifted)
    assert second.board_fen() == drifted.board_fen()  # 2ª lectura consistente se adopta


def test_resync_flips_orientation_on_opposite_start_grid(monkeypatch):
    """Si empieza una nueva partida con el color opuesto abajo, actualiza white_at_bottom."""
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    session, _ = make_session(start_grid(True))
    session.white_at_bottom = True
    session.recognizer = SequenceRecognizer([(start_grid(False), 0.99)])

    board = session._resync(attempts=5)
    assert session.white_at_bottom is False
    assert board.fen() == chess.STARTING_FEN


def test_read_position_fixes_invalid_initial_turn():
    # Rey blanco en jaque por torre negra: con turno de negras la posición es inválida
    invalid_turn_board = chess.Board("8/1K2r3/P2k4/2p5/8/R7/8/8 b - - 0 1")
    grid = board_to_grid(invalid_turn_board, True)
    session, _ = make_session(grid, turn_arg=chess.BLACK)
    session._white_at_bottom_override = True

    board, _ = session.read_position()
    assert board.is_valid()
    assert board.turn == chess.WHITE


def test_overlay_waits_for_new_game_instead_of_stopping_on_game_over(monkeypatch):
    """En modo overlay, al terminar una partida no se apaga: espera la siguiente y sugiere."""
    monkeypatch.setattr("chessbot.game.time.sleep", lambda *_: None)
    # Fool's mate: game over (0-1)
    mate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
    mate_grid = board_to_grid(mate, True)
    fresh_grid = start_grid(True)

    suggestions = []
    session, _ = make_session(mate_grid, engine=FakeEngine(["e2e4"]))
    session.mode = "overlay"
    session.recognizer = SequenceRecognizer(
        [
            (mate_grid, 0.99),  # read_position
            (mate_grid, 0.99),  # verify game over frame 1
            (mate_grid, 0.99),  # verify game over frame 2
            (fresh_grid, 0.99),  # new game frame 1
            (fresh_grid, 0.99),  # new game frame 2
        ]
    )

    def on_suggest(move, white_bottom, region):
        suggestions.append(move)
        session.stop()

    session.on_suggest_move = on_suggest
    session.run()
    assert suggestions == ["e2e4"]
