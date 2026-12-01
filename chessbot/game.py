import time

import chess
import cv2

from .capture.base import Region
from .engine.uci import sample_timing
from .vision import board_detect, move_detect
from .vision.position import (
    board_to_grid,
    grid_to_board,
    infer_turn_from_grid,
    infer_white_at_bottom,
    screen_to_square_name,
    start_grid,
)
from .vision.squares import get_square_img, square_name_to_row_col


class BoardNotFound(RuntimeError):
    pass


class GameSession:
    RECOGNIZER_CHECK_INTERVAL = 250
    MOVE_SETTLE_TICKS = 12
    STEALTH_SETTLE_TICKS = 12

    def __init__(
        self,
        capturer,
        engine,
        book,
        recognizer,
        mouse,
        *,
        depth_mode: bool = False,
        depth: int = 12,
        move_time: float = 2.0,
        timing_mode: str | None = None,
        timing_window: tuple[float, float] | None = None,
        turn_arg: chess.Color | None = None,
        white_at_bottom: bool | None = None,
        confidence_floor: float = 0.75,
        confirm=input,
        log=print,
        mode: str = "play",
        on_suggest_move=None,
        on_clear_suggestion=None,
        on_board_detected=None,
        on_position_update=None,
        on_status=None,
    ):
        self.capturer = capturer
        self.engine = engine
        self.book = book
        self.recognizer = recognizer
        self.mouse = mouse
        self.depth_mode = depth_mode
        self.depth = depth
        self.move_time = move_time
        self.timing_mode = timing_mode
        self.timing_window = timing_window
        self.turn_arg = turn_arg
        self.confidence_floor = confidence_floor
        self.confirm = confirm
        self.log = log
        self.mode = mode
        self.on_suggest_move = on_suggest_move
        self.on_clear_suggestion = on_clear_suggestion
        self.on_board_detected = on_board_detected
        self.on_position_update = on_position_update
        self.on_status = on_status
        self.region: Region | None = None
        self._white_at_bottom_override = white_at_bottom
        self.white_at_bottom = True if white_at_bottom is None else white_at_bottom
        self._depth_control = 32
        self._stopped = False
        self._force_resync = False
        self._flip_turn_requested = False
        self._last_board: chess.Board | None = None
        self._pending_resync_fen: str | None = None
        self._pending_resync_count: int = 0

    def stop(self) -> None:
        self._stopped = True

    def locate(self, attempts: int = 30, wait: float = 1.0) -> Region:
        for _ in range(attempts):
            if self._stopped:
                return None
            region = board_detect.locate_board(self.capturer.grab())
            if region is not None:
                self.region = region
                if self.on_board_detected:
                    self.on_board_detected(region)
                return region
            self.log("Board not found on screen, retrying...")
            time.sleep(wait)
        if self._stopped:
            return None
        raise BoardNotFound("could not find a chessboard on screen; make sure it is fully visible")

    def read_position(self, attempts: int = 8, wait: float = 0.3) -> tuple[chess.Board, bool]:
        last_exc: ValueError | None = None
        for attempt in range(max(1, attempts)):
            if self._stopped:
                raise RuntimeError("sesión detenida")
            img = self.capturer.grab(self.region)
            grid, confidence = self.recognizer.classify_squares(img)
            if self._white_at_bottom_override is not None:
                white_at_bottom = self._white_at_bottom_override
                # Si la pantalla muestra exactamente la posición inicial de 32 piezas
                # orientada al revés, corregir automáticamente evita jugar dado vuelta.
                if grid == start_grid(not white_at_bottom):
                    self.log(
                        "Aviso: posición inicial detectada con la orientación opuesta al bando "
                        "seleccionado; ajustando orientación automáticamente."
                    )
                    white_at_bottom = not white_at_bottom
            elif self._last_board is not None:
                if grid == start_grid(not self.white_at_bottom):
                    white_at_bottom = not self.white_at_bottom
                else:
                    # Al reanudar tras un error, mantener la orientación de la partida en curso
                    white_at_bottom = self.white_at_bottom
            else:
                white_at_bottom = infer_white_at_bottom(grid)
            our_color = chess.WHITE if white_at_bottom else chess.BLACK

            if self.turn_arg == "my_turn":
                turn = our_color
            elif self.turn_arg == "opponent_turn":
                turn = not our_color
            elif self.turn_arg is not None and self.turn_arg in (chess.WHITE, chess.BLACK):
                turn = self.turn_arg
            elif grid in (start_grid(True), start_grid(False)):
                turn = chess.WHITE
            else:
                turn = infer_turn_from_grid(grid, white_at_bottom)
            try:
                board = grid_to_board(grid, white_at_bottom, turn)
            except ValueError as exc:
                last_exc = exc
                if attempt + 1 < attempts:
                    self.log(f"Lectura inicial incompleta ({exc}), reintentando...")
                    time.sleep(wait)
                    continue
                raise
            if not board.is_valid():
                alt = board.copy(stack=False)
                alt.turn = not board.turn
                if alt.is_valid():
                    self.log("Turno inicial ajustado automáticamente (la posición era inválida con el turno anterior).")
                    board = alt
            if float(confidence.min()) < self.confidence_floor:
                flagged = sorted(
                    (
                        (float(confidence[row, col]), screen_to_square_name(row, col, white_at_bottom))
                        for row in range(8)
                        for col in range(8)
                        if float(confidence[row, col]) < self.confidence_floor
                    ),
                )
                worst = ", ".join(f"{name}={conf:.2f}" for conf, name in flagged[:5])
                self.log(
                    f"Low recognition confidence on {len(flagged)} square(s) ({worst}). Detected position:"
                )
                self.log(board.fen())
                answer = self.confirm("Continue with this position? [Y/n]: ")
                if answer.strip().lower().startswith("n"):
                    raise SystemExit("aborted: position not confirmed")
            return board, white_at_bottom
        assert last_exc is not None
        raise last_exc

    def run(self) -> None:
        if self.region is None:
            self.locate()
        if self._stopped or self.region is None:
            return
        self.log(f"Board region: {self.region}")
        board, self.white_at_bottom = self.read_position()
        if self._last_board is not None:
            # Reanudación tras un error: conservar el turno de la partida en curso
            # en vez de volver a suponer "es mi turno".
            board = self._adopt_resync(self._last_board, board, force=True)
        our_color = chess.WHITE if self.white_at_bottom else chess.BLACK
        self.log(f"Playing {chess.COLOR_NAMES[our_color]}; position: {board.fen()}")
        if self.on_position_update:
            self.on_position_update(board, self.white_at_bottom)
        old = self._grab_gray()
        total_moves = 0
        last_suggested_key: tuple[str, chess.Color] | None = None

        while not self._stopped:
            if board.is_game_over():
                if self.mode != "overlay":
                    break
                # En modo overlay, confirmar antes de declarar fin de partida y
                # quedarse esperando una nueva partida en vez de apagarse solo.
                verified = self._safe_resync(board, attempts=4, wait=0.25)
                if verified is not None and verified.board_fen() != board.board_fen():
                    board = self._adopt_resync(board, verified, force=True)
                    old = self._grab_gray()
                    last_suggested_key = None
                    if self.on_position_update:
                        self.on_position_update(board, self.white_at_bottom)
                    continue
                if self.on_clear_suggestion:
                    self.on_clear_suggestion()
                result_str = board.result()
                self.log(f"Partida terminada ({result_str}); esperando nueva partida...")
                if self.on_status:
                    self.on_status(f"🏁 Partida terminada ({result_str}) — esperando nueva partida...")
                next_board = self._wait_for_new_game(board)
                if self._stopped or next_board is None:
                    break
                board = next_board
                old = self._grab_gray()
                last_suggested_key = None
                our_color = chess.WHITE if self.white_at_bottom else chess.BLACK
                self.log(f"Nueva partida detectada ({chess.COLOR_NAMES[our_color]}): {board.fen()}")
                if self.on_position_update:
                    self.on_position_update(board, self.white_at_bottom)
                continue

            our_color = chess.WHITE if self.white_at_bottom else chess.BLACK
            self._last_board = board

            if board.turn == our_color:
                suggest_key = (board.board_fen(), board.turn)
                if self.mode == "play" or suggest_key != last_suggested_key:
                    move, top_moves, eval_score, eval_text = self._choose_move(board, total_moves)
                    if self._stopped:
                        break
                    if not move:
                        # Posición inválida/ilegible: intentar invertir turno si eso la hace válida
                        # antes de releer la pantalla.
                        alt = board.copy(stack=False)
                        alt.turn = not board.turn
                        if alt.is_valid():
                            self.log("Posición inválida corregida cambiando el turno.")
                            board = alt
                            last_suggested_key = None
                            if self.on_clear_suggestion:
                                self.on_clear_suggestion()
                            if self.on_position_update:
                                self.on_position_update(board, self.white_at_bottom)
                            continue
                        time.sleep(0.5)
                        board = self._adopt_resync(board, self._safe_resync(board), force=True)
                        old = self._grab_gray()
                        last_suggested_key = None
                        if self.on_position_update:
                            self.on_position_update(board, self.white_at_bottom)
                        continue
                    if self.mode == "play":
                        old = self._execute_move(move)
                        board.push(chess.Move.from_uci(move))
                        total_moves += 1
                        self.log(f"We played {move}")
                        if self.on_position_update:
                            self.on_position_update(board, self.white_at_bottom)
                        continue
                    # Modo Overlay / Asistente: no hace clics, muestra sugerencia en pantalla
                    last_suggested_key = suggest_key
                    self.log(f"Sugerencia: {move}")
                    if self.on_suggest_move:
                        self.on_suggest_move(move, self.white_at_bottom, self.region)

            result = self._await_opponent(board, old, expected_turn=board.turn)
            if self._stopped or result[0] == "stop":
                break
            if result[0] == "flip_turn":
                alt = board.copy(stack=False)
                alt.turn = not board.turn
                if alt.is_valid():
                    board = alt
                    last_suggested_key = None
                    old = self._grab_gray()
                    our_color = chess.WHITE if self.white_at_bottom else chess.BLACK
                    self.log(f"Turno cambiado manualmente a {chess.COLOR_NAMES[board.turn]}.")
                    if board.turn != our_color and self.on_clear_suggestion:
                        self.on_clear_suggestion()
                    if self.on_position_update:
                        self.on_position_update(board, self.white_at_bottom)
                else:
                    self.log("No se pudo cambiar el turno: la posición sería ilegal con el otro turno.")
                continue
            if result[0] == "resync":
                resynced, forced = result[1], result[2]
                prev_fen, prev_turn = board.board_fen(), board.turn
                board = self._adopt_resync(board, resynced, force=forced)
                our_color = chess.WHITE if self.white_at_bottom else chess.BLACK
                changed = (board.board_fen() != prev_fen) or (board.turn != prev_turn)
                if forced:
                    last_suggested_key = None
                if changed:
                    old = self._grab_gray()
                    last_suggested_key = None
                    if board.turn != our_color and self.on_clear_suggestion:
                        self.on_clear_suggestion()
                    self.log(f"Re-synced position: {board.fen()}")
                    if self.on_position_update:
                        self.on_position_update(board, self.white_at_bottom)
                elif resynced is not None and resynced.board_fen() == prev_fen:
                    # La pantalla coincide con el tablero actual (falsa alarma por hover/resaltado):
                    # actualizar referencia visual para no re-disparar, sin borrar la sugerencia.
                    old = self._grab_gray()
                continue

            was_our_turn = board.turn == our_color
            played, old = result[1], result[2]
            mover = "Nosotros" if was_our_turn else "Rival"
            board.push(chess.Move.from_uci(played))
            total_moves += 1
            last_suggested_key = None
            self._pending_resync_fen = None
            self._pending_resync_count = 0
            if was_our_turn and self.on_clear_suggestion:
                self.on_clear_suggestion()
            self.log(f"{mover} jugó {played}")
            if self.on_position_update:
                self.on_position_update(board, self.white_at_bottom)
        if not self._stopped and board.is_game_over():
            self.log(f"Game over: {board.result()}")

    def _wait_for_new_game(self, ended_board: chess.Board) -> chess.Board | None:
        """Espera sin cerrarse a que aparezca una nueva partida (o posición jugable)."""
        ended_fen = ended_board.board_fen()
        while not self._stopped:
            time.sleep(0.5)
            candidate = self._safe_resync(ended_board, attempts=2, wait=0.2)
            if candidate is None:
                continue
            cand_fen = candidate.board_fen()
            if cand_fen == ended_fen:
                continue
            if cand_fen == chess.STARTING_BOARD_FEN:
                candidate.turn = chess.WHITE
                return candidate
            if candidate.is_valid() and not candidate.is_game_over():
                return candidate
            alt = candidate.copy(stack=False)
            alt.turn = not candidate.turn
            if alt.is_valid() and not alt.is_game_over():
                return alt
        return None

    def _grab_gray(self):
        return cv2.cvtColor(self.capturer.grab(self.region), cv2.COLOR_BGR2GRAY)

    def request_resync(self) -> None:
        """Pedido externo (hotkey F7 / botón) de releer el tablero completo, thread-safe."""
        self._force_resync = True

    def request_flip_turn(self) -> None:
        """Pedido externo (hotkey F9 / botón) de invertir el turno actual, thread-safe."""
        self._flip_turn_requested = True

    def _safe_resync(self, board: chess.Board, attempts: int = 30, wait: float = 0.5) -> chess.Board | None:
        """Relee la pantalla sin lanzar excepciones: None si no se pudo leer."""
        try:
            return self._resync(attempts=attempts, wait=wait, expected_turn=board.turn)
        except (RuntimeError, ValueError) as exc:
            self.log(f"Re-sync fallido: {exc} — se mantiene la posición actual.")
            return None

    def _adopt_resync(self, current: chess.Board, resynced: chess.Board | None, force: bool = False) -> chess.Board:
        """Decide qué hacer con una relectura de pantalla.

        1. Igual a la actual                   -> falso positivo, no cambia nada.
        2. Explicable con 1 jugada legal       -> se juega esa jugada (el turno pasa solo).
        3. Explicable con 2 jugadas legales    -> se juegan ambas (tu jugada + la del rival).
        4. Corrección de última jugada         -> si la última jugada se registró a medio arrastre,
                                                  se corrige deshaciéndola y aplicando la real.
        5. Jugada legal del turno opuesto      -> auto-corrige si el turno quedó invertido.
        6. Reinicio a posición inicial         -> adopta partida nueva con turno de blancas.
        7. Diferencia chica sin jugada legal   -> ignora errores aislados; si persiste en
                                                  lecturas consecutivas, adopta para no quedar trabado.
        8. Diferencia grande o forzada         -> adopta conservando el turno válido.
        """
        if resynced is None:
            return current
        target = resynced.board_fen()
        if target == current.board_fen():
            self._pending_resync_fen = None
            self._pending_resync_count = 0
            return current

        # 1. Una jugada legal desde la posición actual
        for m1 in list(current.legal_moves):
            b1 = current.copy(stack=True)
            b1.push(m1)
            if b1.board_fen() == target:
                self._pending_resync_fen = None
                self._pending_resync_count = 0
                self.log(f"Re-sync: jugada detectada {m1.uci()}")
                return b1

        # 2. Corrección de la última jugada (p. ej. pieza detectada en una casilla intermedia al arrastrar)
        if current.move_stack:
            prev = current.copy(stack=True)
            last_move = prev.pop()
            for m1 in list(prev.legal_moves):
                if m1.from_square != last_move.from_square:
                    continue
                b1 = prev.copy(stack=True)
                b1.push(m1)
                if b1.board_fen() == target:
                    self._pending_resync_fen = None
                    self._pending_resync_count = 0
                    self.log(f"Re-sync: jugada corregida {last_move.uci()} -> {m1.uci()}")
                    return b1
            for m1 in list(prev.legal_moves):
                if m1.from_square != last_move.from_square:
                    continue
                b1 = prev.copy(stack=True)
                b1.push(m1)
                for m2 in list(b1.legal_moves):
                    b1.push(m2)
                    if b1.board_fen() == target:
                        self._pending_resync_fen = None
                        self._pending_resync_count = 0
                        self.log(f"Re-sync: jugada corregida {last_move.uci()} -> {m1.uci()} {m2.uci()}")
                        return b1
                    b1.pop()

        # 3. Dos jugadas legales seguidas (nuestra jugada + respuesta del rival)
        for m1 in list(current.legal_moves):
            b1 = current.copy(stack=True)
            b1.push(m1)
            for m2 in list(b1.legal_moves):
                b1.push(m2)
                if b1.board_fen() == target:
                    self._pending_resync_fen = None
                    self._pending_resync_count = 0
                    self.log(f"Re-sync: jugadas detectadas {m1.uci()} {m2.uci()}")
                    return b1
                b1.pop()

        # 4. Auto-corrección de turno invertido: 1 jugada legal del bando contrario
        flipped = current.copy(stack=False)
        flipped.turn = not current.turn
        if flipped.is_valid():
            for m1 in list(flipped.legal_moves):
                b1 = flipped.copy(stack=True)
                b1.push(m1)
                if b1.board_fen() == target:
                    self._pending_resync_fen = None
                    self._pending_resync_count = 0
                    self.log(f"Re-sync: turno corregido y jugada detectada {m1.uci()}")
                    return b1

        # 5. Nueva partida (posición inicial) aunque falten pocas jugadas (diff <= 3)
        if target == chess.STARTING_BOARD_FEN:
            self._pending_resync_fen = None
            self._pending_resync_count = 0
            adopted = resynced.copy(stack=False)
            adopted.turn = chess.WHITE
            return adopted

        diff = sum(
            1 for sq in chess.SQUARES if current.piece_at(sq) != resynced.piece_at(sq)
        )
        if diff <= 3 and not force:
            if target == self._pending_resync_fen:
                self._pending_resync_count += 1
            else:
                self._pending_resync_fen = target
                self._pending_resync_count = 1
            required = 3 if diff == 1 else 2
            if self._pending_resync_count < required:
                self.log(
                    f"Re-sync ignorado: {diff} casilla(s) distintas sin jugada legal "
                    f"(probable error de lectura; {self._pending_resync_count}/{required})."
                )
                return current
            self.log(
                f"Re-sync confirmado tras {self._pending_resync_count} lecturas consistentes "
                f"({diff} casilla(s) distintas)."
            )

        self._pending_resync_fen = None
        self._pending_resync_count = 0
        adopted = resynced.copy(stack=False)
        adopted.turn = chess.WHITE if target == chess.STARTING_BOARD_FEN else current.turn
        if not adopted.is_valid():
            adopted.turn = not adopted.turn
            if not adopted.is_valid():
                self.log("Re-sync descartado: la posición leída es imposible.")
                return current
        return adopted

    def _choose_move(self, board: chess.Board, total_moves: int) -> tuple[str, list[str], float, str]:
        chosen_t = sample_timing(self.timing_window) if self.timing_mode else 0.0
        start_ts = time.time()
        if not board.is_valid():
            # Una posición imposible (rey en jaque del bando que no mueve, etc.)
            # puede tumbar a Stockfish: mejor no enviarla y releer la pantalla.
            self.log(f"Posición inválida, no se consulta al motor: {board.fen()}")
            return "", [], 0.0, ""
        move = self.book.probe(board) if self.book else None
        top_moves: list[str] = [move] if move else []
        eval_score: float = 0.0
        eval_text: str = ""

        if move is None:
            for attempt in range(2):
                try:
                    if self.depth_mode:
                        move = self.engine.best_move(board, depth=self.depth)
                        self._maybe_deepen(board)
                    elif self.timing_mode in ("engine", "both"):
                        move = self.engine.best_move(board, move_time=chosen_t)
                    else:
                        move = self.engine.best_move(board, move_time=self.move_time)
                    break
                except Exception as exc:
                    if attempt == 0 and hasattr(self.engine, "restart"):
                        self.log(f"Error en el motor UCI: {exc} — reiniciando Stockfish...")
                        try:
                            self.engine.restart()
                            continue
                        except Exception as exc2:
                            exc = exc2
                    raise RuntimeError(f"el motor UCI falló: {exc}") from exc
            top_moves = [move] if move else []
        if self.timing_mode in ("delay", "both"):
            remaining = chosen_t - (time.time() - start_ts)
            if remaining > 0:
                time.sleep(remaining)
        return move, top_moves, eval_score, eval_text

    def _maybe_deepen(self, board: chess.Board) -> None:
        pieces = len(board.piece_map())
        if pieces < self._depth_control and pieces % 2 == 0:
            self._depth_control = pieces
            self.depth += 1
            self.log(f"Depth increased to {self.depth}")

    def _execute_move(self, move: str):
        self.mouse.play_move(move, self.white_at_bottom, self.region)
        deadline = time.time() + 5.0
        start_rc = square_name_to_row_col(move[:2], self.white_at_bottom)
        end_rc = square_name_to_row_col(move[2:4], self.white_at_bottom)
        while time.time() < deadline:
            img = self._grab_gray()
            if move_detect.is_empty(get_square_img(*start_rc, img)) and not move_detect.is_empty(
                get_square_img(*end_rc, img)
            ):
                return img
            time.sleep(0.05)
        self.log("Move did not appear; if a promotion dialog is open, finish it manually.")
        self.confirm("Press Enter once the move is on the board: ")
        return self._grab_gray()

    def _await_opponent(self, board: chess.Board, old, expected_turn: chess.Color | None = None):
        checks_since_recognizer = 0
        stealth_candidate: str | None = None
        stealth_ticks = 0
        while not self._stopped:
            time.sleep(0.01)
            if self._flip_turn_requested:
                self._flip_turn_requested = False
                return ("flip_turn", None, None)
            if self._force_resync:
                self._force_resync = False
                return ("resync", self._safe_resync(board), True)
            new = self._grab_gray()
            if move_detect.board_changed(old, new):
                break
            stealth = move_detect.detect_stealth_move(new, board, self.white_at_bottom)
            if stealth and stealth == stealth_candidate:
                stealth_ticks += 1
                if stealth_ticks >= self.STEALTH_SETTLE_TICKS:
                    return ("move", stealth, new)
            else:
                stealth_candidate = stealth
                stealth_ticks = 1 if stealth else 0
            checks_since_recognizer += 1
            if checks_since_recognizer >= self.RECOGNIZER_CHECK_INTERVAL:
                checks_since_recognizer = 0
                grid, confidence = self.recognizer.classify_squares(self.capturer.grab(self.region))
                if float(confidence.min()) >= self.confidence_floor and grid != board_to_grid(
                    board, self.white_at_bottom
                ):
                    return ("resync", self._safe_resync(board), False)
        if self._stopped:
            return ("stop", None, None)
        stable_ticks = 0
        stable_misses = 0
        while not self._stopped:
            time.sleep(0.01)
            if self._flip_turn_requested:
                self._flip_turn_requested = False
                return ("flip_turn", None, None)
            if self._force_resync:
                self._force_resync = False
                return ("resync", self._safe_resync(board), True)
            current = self._grab_gray()
            if move_detect.board_changed(new, current):
                new = current
                stable_ticks = 0
                continue
            stable_ticks += 1
            if stable_ticks < self.MOVE_SETTLE_TICKS:
                continue
            moves = move_detect.find_candidate_moves(old, current, self.white_at_bottom, board)
            if len(moves) == 1:
                return ("move", moves[0], current)
            stable_misses += 1
            if stable_misses > 40:
                return ("resync", self._safe_resync(board), False)
        return ("stop", None, None)

    RESYNC_SOFT_FLOOR = 0.70

    def _resync(self, attempts: int = 30, wait: float = 0.5, expected_turn: chess.Color | None = None) -> chess.Board:
        our_color = expected_turn if expected_turn is not None else (chess.WHITE if self.white_at_bottom else chess.BLACK)
        best: tuple[float, chess.Board] | None = None
        last_grid = None
        for _ in range(attempts):
            if self._stopped:
                raise RuntimeError("sesión detenida")
            img = self.capturer.grab(self.region)
            grid, confidence = self.recognizer.classify_squares(img)
            min_conf = float(confidence.min())
            if min_conf >= self.confidence_floor:
                # Exigir dos lecturas idénticas seguidas: evita adoptar un cuadro
                # tomado a mitad de una animación de pieza.
                if grid == last_grid:
                    if grid == start_grid(not self.white_at_bottom):
                        self.white_at_bottom = not self.white_at_bottom
                        self.log(
                            f"Nueva partida detectada con orientación opuesta: jugando "
                            f"{'blancas' if self.white_at_bottom else 'negras'}."
                        )
                        return grid_to_board(grid, self.white_at_bottom, chess.WHITE)
                    try:
                        return grid_to_board(grid, self.white_at_bottom, our_color)
                    except ValueError as exc:
                        self.log(f"Re-sync attempt failed: {exc}")
                last_grid = grid
                time.sleep(0.15)
                continue
            else:
                last_grid = None
                self.log(f"Re-sync attempt failed: confidence {min_conf:.2f} below floor")
                if min_conf >= self.RESYNC_SOFT_FLOOR and (best is None or min_conf > best[0]):
                    if grid != start_grid(not self.white_at_bottom):
                        try:
                            best = (min_conf, grid_to_board(grid, self.white_at_bottom, our_color))
                        except ValueError:
                            pass
            time.sleep(wait)
        if best is not None:
            # a persistent single low-confidence square (tiny board, unusual piece
            # style) should not kill the game: a legal read above the soft floor
            # beats crashing
            self.log(
                f"Re-sync: adopting best-effort read at confidence {best[0]:.2f} "
                f"(floor {self.confidence_floor})"
            )
            return best[1]
        raise RuntimeError("could not re-sync position from screen")
