import chess

CLASSES = ["empty", "wP", "wN", "wB", "wR", "wQ", "wK", "bP", "bN", "bB", "bR", "bQ", "bK"]


def label_to_piece(label: str) -> chess.Piece | None:
    if label == "empty":
        return None
    symbol = label[1] if label[0] == "w" else label[1].lower()
    return chess.Piece.from_symbol(symbol)


def piece_to_label(piece: chess.Piece | None) -> str:
    if piece is None:
        return "empty"
    color = "w" if piece.color == chess.WHITE else "b"
    return color + piece.symbol().upper()


def _screen_to_square(row: int, col: int, white_at_bottom: bool) -> int:
    if white_at_bottom:
        return chess.square(col, 7 - row)
    return chess.square(7 - col, row)


def screen_to_square_name(row: int, col: int, white_at_bottom: bool) -> str:
    return chess.square_name(_screen_to_square(row, col, white_at_bottom))


def infer_white_at_bottom(grid: list[list[str]]) -> bool:
    """Infiere si las blancas están en la parte inferior del tablero.

    Pondera por distancia al centro vertical (row - 3.5) y da mayor peso a los
    reyes y piezas mayores que a los peones, para evitar que peones rivales
    avanzados hacia nuestro lado inviertan la orientación.
    """
    score = 0.0
    for row in range(8):
        pos = row - 3.5  # negativo arriba (0..3), positivo abajo (4..7)
        for col in range(8):
            label = grid[row][col]
            if label == "empty":
                continue
            piece_type = label[1]
            if piece_type == "K":
                weight = 3.0
            elif piece_type == "P":
                weight = 1.0
            else:
                weight = 1.5
            sign = 1.0 if label[0] == "w" else -1.0
            score += sign * weight * pos
    return score >= 0.0


def board_to_grid(board: chess.Board, white_at_bottom: bool) -> list[list[str]]:
    return [
        [piece_to_label(board.piece_at(_screen_to_square(row, col, white_at_bottom))) for col in range(8)]
        for row in range(8)
    ]


def start_grid(white_at_bottom: bool) -> list[list[str]]:
    return board_to_grid(chess.Board(), white_at_bottom)


def infer_turn_from_grid(grid: list[list[str]], white_at_bottom: bool) -> chess.Color:
    """Infiere el turno basándose en las piezas desplazadas respecto a la posición inicial."""
    ref_grid = start_grid(white_at_bottom)
    if grid == ref_grid:
        return chess.WHITE

    white_displaced = 0
    black_displaced = 0
    for r in range(8):
        for c in range(8):
            actual = grid[r][c]
            expected = ref_grid[r][c]
            if expected.startswith("w") and actual != expected:
                white_displaced += 1
            elif expected.startswith("b") and actual != expected:
                black_displaced += 1

    if white_displaced > black_displaced:
        return chess.BLACK
    return chess.WHITE


def _castling_rights(board: chess.Board) -> int:
    rights = 0
    if board.piece_at(chess.E1) == chess.Piece.from_symbol("K"):
        if board.piece_at(chess.H1) == chess.Piece.from_symbol("R"):
            rights |= chess.BB_H1
        if board.piece_at(chess.A1) == chess.Piece.from_symbol("R"):
            rights |= chess.BB_A1
    if board.piece_at(chess.E8) == chess.Piece.from_symbol("k"):
        if board.piece_at(chess.H8) == chess.Piece.from_symbol("r"):
            rights |= chess.BB_H8
        if board.piece_at(chess.A8) == chess.Piece.from_symbol("r"):
            rights |= chess.BB_A8
    return rights


def grid_to_board(grid: list[list[str]], white_at_bottom: bool, turn: chess.Color) -> chess.Board:
    board = chess.Board(None)
    for row in range(8):
        for col in range(8):
            piece = label_to_piece(grid[row][col])
            if piece is not None:
                board.set_piece_at(_screen_to_square(row, col, white_at_bottom), piece)
    board.turn = turn
    board.castling_rights = _castling_rights(board)
    _validate(board)
    return board


def _validate(board: chess.Board) -> None:
    for color in (chess.WHITE, chess.BLACK):
        if len(board.pieces(chess.KING, color)) != 1:
            raise ValueError("expected exactly one king per side; recognition is likely wrong")
    pawns = board.pieces(chess.PAWN, chess.WHITE) | board.pieces(chess.PAWN, chess.BLACK)
    if any(chess.square_rank(sq) in (0, 7) for sq in pawns):
        raise ValueError("pawn on a back rank; recognition is likely wrong")
