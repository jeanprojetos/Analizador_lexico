#!/usr/bin/env python3
"""
Analisador Léxico para a mini-linguagem MiniLang.

Implementa reconhecimento via Autômato Finito Determinístico (AFD) codificado
explicitamente com controle de fita (cabeçote, linha e coluna), sem uso de
expressões regulares ou bibliotecas externas de análise léxica.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple


EOF: str = "\0"

KEYWORDS: Set[str] = {
    "se",
    "senao",
    "enquanto",
    "para",
    "inteiro",
    "real",
    "retorna",
    "verdadeiro",
    "falso",
    "escreva",
    "leia",
}

SINGLE_CHAR_DELIMITERS: Dict[str, str] = {
    "(": "LPAREN",
    ")": "RPAREN",
    "{": "LBRACE",
    "}": "RBRACE",
    "[": "LBRACKET",
    "]": "RBRACKET",
    ";": "SEMICOLON",
    ",": "COMMA",
    ":": "COLON",
}

SINGLE_CHAR_OPERATORS: Dict[str, str] = {
    "+": "PLUS",
    "-": "MINUS",
    "*": "STAR",
    "/": "SLASH",
    "%": "PERCENT",
    "=": "ASSIGN",
    "<": "LT",
    ">": "GT",
    "!": "NOT",
}

TWO_CHAR_OPERATORS: Dict[str, str] = {
    "==": "EQ",
    "!=": "NEQ",
    "<=": "LTE",
    ">=": "GTE",
    "&&": "AND",
    "||": "OR",
}


class TokenType(str, Enum):
    KEYWORD = "KEYWORD"
    IDENTIFIER = "IDENTIFIER"
    INT_LITERAL = "INT_LITERAL"
    REAL_LITERAL = "REAL_LITERAL"
    OPERATOR = "OPERATOR"
    DELIMITER = "DELIMITER"
    EOF = "EOF"


class AutomatonState(Enum):
    """Estados formais do Autômato Finito Determinístico."""

    START = auto()
    IN_IDENT = auto()
    IN_INT = auto()
    IN_REAL_DOT = auto()
    IN_REAL_FRAC = auto()
    IN_LINE_COMMENT = auto()
    IN_BLOCK_COMMENT = auto()
    IN_BLOCK_COMMENT_STAR = auto()


@dataclass(frozen=True)
class Token:
    token_type: TokenType
    lexeme: str
    line: int
    column: int

    def format_line(self) -> str:
        return (
            f"[{self.line}:{self.column}] "
            f"{self.token_type.value:<12} -> {self.lexeme!r}"
        )


class LexicalError(Exception):
    """Exceção lançada quando o AFD encontra símbolo inválido ou lexema malformado."""

    def __init__(self, message: str, line: int, column: int) -> None:
        self.message = message
        self.line = line
        self.column = column
        super().__init__(f"Erro léxico na linha {line}, coluna {column}: {message}")


class SourceTape:
    """
    Representa a fita de entrada do código-fonte.

    Mantém o índice atual (cabeçote de leitura) e as coordenadas exatas
    de linha e coluna para rastreamento de tokens e erros léxicos.
    """

    def __init__(self, source: str) -> None:
        # Normaliza CRLF para LF preservando contagem de linhas de forma consistente
        self._tape: str = source.replace("\r\n", "\n").replace("\r", "\n")
        self._pos: int = 0
        self._line: int = 1
        self._column: int = 1

    @property
    def line(self) -> int:
        return self._line

    @property
    def column(self) -> int:
        return self._column

    def peek(self, offset: int = 0) -> str:
        """Consulta um símbolo na fita sem avançar o cabeçote (lookahead)."""
        idx = self._pos + offset
        if 0 <= idx < len(self._tape):
            return self._tape[idx]
        return EOF

    def advance(self) -> str:
        """Consome o símbolo atual da fita e atualiza linha/coluna."""
        ch = self.peek(0)
        if ch == EOF:
            return EOF
        self._pos += 1
        if ch == "\n":
            self._line += 1
            self._column = 1
        else:
            self._column += 1
        return ch


def _is_alpha_or_underscore(ch: str) -> bool:
    return ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ch == "_"


def _is_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _is_alnum_or_underscore(ch: str) -> bool:
    return _is_alpha_or_underscore(ch) or _is_digit(ch)


def _is_whitespace(ch: str) -> bool:
    return ch in (" ", "\t", "\n")


class LexerAutomaton:
    """
    Analisador léxico implementado como máquina de estados explícita (AFD).

    A cada chamada de `next_token()`, o autômato inicia em `START`, consome
    espaços/comentários ou lê um lexema completo até atingir um estado de
    aceitação ou disparar `LexicalError` com linha e coluna exatas.
    """

    def __init__(self, tape: SourceTape) -> None:
        self.tape = tape

    def tokenize(self) -> Tuple[List[Token], List[LexicalError]]:
        """
        Executa a varredura completa da fita.

        Em caso de erro léxico, registra o erro com linha e coluna exatas e
        tenta sincronizar no próximo caractere para reportar múltiplos erros
        quando possível, ou interromper conforme desejado. Aqui coletamos os
        erros encontrados sem gerar tokens inválidos corrompidos.
        """
        tokens: List[Token] = []
        errors: List[LexicalError] = []

        while True:
            try:
                token = self.next_token()
                tokens.append(token)
                if token.token_type == TokenType.EOF:
                    break
            except LexicalError as err:
                errors.append(err)
                # Recuperação simples: avança a fita até próximo delimitador/espaço/EOF
                while self.tape.peek(0) != EOF and not (
                    _is_whitespace(self.tape.peek(0))
                    or self.tape.peek(0) in SINGLE_CHAR_DELIMITERS
                ):
                    self.tape.advance()
                if self.tape.peek(0) == EOF:
                    tokens.append(
                        Token(
                            TokenType.EOF,
                            "EOF",
                            self.tape.line,
                            self.tape.column,
                        )
                    )
                    break

        return tokens, errors

    def next_token(self) -> Token:
        """Executa o diagrama de estados até produzir um único Token ou erro."""
        state = AutomatonState.START
        lexeme_chars: List[str] = []
        start_line = self.tape.line
        start_col = self.tape.column

        while True:
            ch = self.tape.peek(0)

            if state == AutomatonState.START:
                start_line = self.tape.line
                start_col = self.tape.column
                lexeme_chars.clear()

                if ch == EOF:
                    return Token(TokenType.EOF, "EOF", start_line, start_col)

                if _is_whitespace(ch):
                    self.tape.advance()
                    continue

                # Comentários: // (linha) ou /* (bloco)
                if ch == "/" and self.tape.peek(1) == "/":
                    self.tape.advance()
                    self.tape.advance()
                    state = AutomatonState.IN_LINE_COMMENT
                    continue

                if ch == "/" and self.tape.peek(1) == "*":
                    self.tape.advance()
                    self.tape.advance()
                    state = AutomatonState.IN_BLOCK_COMMENT
                    continue

                # Identificadores e palavras-chave
                if _is_alpha_or_underscore(ch):
                    lexeme_chars.append(self.tape.advance())
                    state = AutomatonState.IN_IDENT
                    continue

                # Números inteiros ou reais
                if _is_digit(ch):
                    lexeme_chars.append(self.tape.advance())
                    state = AutomatonState.IN_INT
                    continue

                # Operadores compostos de 2 caracteres
                two_char = ch + self.tape.peek(1)
                if two_char in TWO_CHAR_OPERATORS:
                    self.tape.advance()
                    self.tape.advance()
                    return Token(
                        TokenType.OPERATOR, two_char, start_line, start_col
                    )

                # Operadores de 1 caractere
                if ch in SINGLE_CHAR_OPERATORS:
                    self.tape.advance()
                    return Token(TokenType.OPERATOR, ch, start_line, start_col)

                # Delimitadores de 1 caractere
                if ch in SINGLE_CHAR_DELIMITERS:
                    self.tape.advance()
                    return Token(TokenType.DELIMITER, ch, start_line, start_col)

                # Qualquer outro símbolo fora do alfabeto válido da linguagem
                err_line, err_col = self.tape.line, self.tape.column
                self.tape.advance()
                raise LexicalError(
                    f"símbolo inválido {ch!r}", err_line, err_col
                )

            elif state == AutomatonState.IN_IDENT:
                if _is_alnum_or_underscore(ch):
                    lexeme_chars.append(self.tape.advance())
                else:
                    lexeme = "".join(lexeme_chars)
                    tok_type = (
                        TokenType.KEYWORD if lexeme in KEYWORDS else TokenType.IDENTIFIER
                    )
                    return Token(tok_type, lexeme, start_line, start_col)

            elif state == AutomatonState.IN_INT:
                if _is_digit(ch):
                    lexeme_chars.append(self.tape.advance())
                elif ch == ".":
                    # Só inicia parte fracionária se houver dígito logo após '.'
                    if _is_digit(self.tape.peek(1)):
                        lexeme_chars.append(self.tape.advance())
                        state = AutomatonState.IN_REAL_DOT
                    else:
                        err_line, err_col = self.tape.line, self.tape.column
                        lexeme_chars.append(self.tape.advance())
                        raise LexicalError(
                            f"número real malformado {''.join(lexeme_chars)!r} "
                            "(esperado dígito após '.')",
                            err_line,
                            err_col,
                        )
                elif _is_alpha_or_underscore(ch):
                    # Ex.: 123abc é inválido em MiniLang
                    err_line, err_col = self.tape.line, self.tape.column
                    while _is_alnum_or_underscore(self.tape.peek(0)):
                        lexeme_chars.append(self.tape.advance())
                    raise LexicalError(
                        f"número malformado {''.join(lexeme_chars)!r} "
                        "(caractere alfabético inesperado em literal numérico)",
                        err_line,
                        err_col,
                    )
                else:
                    return Token(
                        TokenType.INT_LITERAL,
                        "".join(lexeme_chars),
                        start_line,
                        start_col,
                    )

            elif state == AutomatonState.IN_REAL_DOT:
                if _is_digit(ch):
                    lexeme_chars.append(self.tape.advance())
                    state = AutomatonState.IN_REAL_FRAC
                else:
                    err_line, err_col = self.tape.line, self.tape.column
                    raise LexicalError(
                        f"número real malformado {''.join(lexeme_chars)!r}",
                        err_line,
                        err_col,
                    )

            elif state == AutomatonState.IN_REAL_FRAC:
                if _is_digit(ch):
                    lexeme_chars.append(self.tape.advance())
                elif ch == "." or _is_alpha_or_underscore(ch):
                    # Ex.: 3.14.15 ou 3.14f
                    err_line, err_col = self.tape.line, self.tape.column
                    while _is_alnum_or_underscore(self.tape.peek(0)) or (
                        self.tape.peek(0) == "."
                    ):
                        lexeme_chars.append(self.tape.advance())
                    raise LexicalError(
                        f"número real malformado {''.join(lexeme_chars)!r}",
                        err_line,
                        err_col,
                    )
                else:
                    return Token(
                        TokenType.REAL_LITERAL,
                        "".join(lexeme_chars),
                        start_line,
                        start_col,
                    )

            elif state == AutomatonState.IN_LINE_COMMENT:
                if ch == EOF:
                    return Token(
                        TokenType.EOF,
                        "EOF",
                        self.tape.line,
                        self.tape.column,
                    )
                if ch == "\n":
                    self.tape.advance()
                    state = AutomatonState.START
                else:
                    self.tape.advance()

            elif state == AutomatonState.IN_BLOCK_COMMENT:
                if ch == EOF:
                    raise LexicalError(
                        "comentário de bloco '/*' não fechado até o fim do arquivo",
                        start_line,
                        start_col,
                    )
                if ch == "*":
                    self.tape.advance()
                    state = AutomatonState.IN_BLOCK_COMMENT_STAR
                else:
                    self.tape.advance()

            elif state == AutomatonState.IN_BLOCK_COMMENT_STAR:
                if ch == EOF:
                    raise LexicalError(
                        "comentário de bloco '/*' não fechado até o fim do arquivo",
                        start_line,
                        start_col,
                    )
                if ch == "/":
                    self.tape.advance()
                    state = AutomatonState.START
                elif ch == "*":
                    self.tape.advance()
                else:
                    self.tape.advance()
                    state = AutomatonState.IN_BLOCK_COMMENT


def analyze_source(source: str) -> Tuple[List[Token], List[LexicalError]]:
    """Função de fachada para analisar uma string de código-fonte."""
    tape = SourceTape(source)
    lexer = LexerAutomaton(tape)
    return lexer.tokenize()


def launch_gui(initial_code: str = "") -> None:
    """Interface gráfica simples com Tkinter para testar o analisador léxico."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext

    root = tk.Tk()
    root.title("Analisador Léxico (AFD) - MiniLang")
    root.geometry("920x600")

    top_bar = tk.Frame(root, padx=8, pady=6)
    top_bar.pack(fill=tk.X)

    editor = scrolledtext.ScrolledText(
        root, height=14, font=("Consolas", 11), undo=True
    )
    editor.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 6))
    if initial_code:
        editor.insert("1.0", initial_code)

    output_box = scrolledtext.ScrolledText(
        root, height=12, font=("Consolas", 10), state=tk.DISABLED
    )
    output_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

    def run_analysis() -> None:
        code = editor.get("1.0", tk.END)
        tokens, errors = analyze_source(code)

        output_box.config(state=tk.NORMAL)
        output_box.delete("1.0", tk.END)

        output_box.insert(tk.END, "=== TOKENS RECONHECIDOS ===\n")
        for tok in tokens:
            output_box.insert(tk.END, tok.format_line() + "\n")

        if errors:
            output_box.insert(tk.END, "\n=== ERROS LÉXICOS ===\n")
            for err in errors:
                output_box.insert(tk.END, f"{err}\n")
        else:
            output_box.insert(tk.END, "\nNenhum erro léxico encontrado.\n")

        output_box.config(state=tk.DISABLED)

    def open_file() -> None:
        path = filedialog.askopenfilename(
            title="Selecionar arquivo de código-fonte",
            filetypes=[("Arquivos de código", "*.mini *.txt *.src *.*")],
        )
        if path:
            try:
                with open(path, "r", encoding="utf-8") as fh:
                    editor.delete("1.0", tk.END)
                    editor.insert("1.0", fh.read())
            except OSError as exc:
                messagebox.showerror("Erro ao abrir arquivo", str(exc))

    tk.Button(top_bar, text="Abrir Arquivo", command=open_file).pack(
        side=tk.LEFT, padx=(0, 6)
    )
    tk.Button(top_bar, text="Analisar Léxico", command=run_analysis).pack(
        side=tk.LEFT
    )

    root.mainloop()


SAMPLE_CODE = """// Exemplo em MiniLang
inteiro contador = 0;
real pi = 3.14;

/* Loop de contagem
   com verificação relacional */
enquanto (contador < 10 && pi != 0.0) {
    contador = contador + 1;
}

escreva(contador);
"""


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analisador léxico baseado em AFD para a mini-linguagem MiniLang."
    )
    parser.add_argument(
        "arquivo",
        nargs="?",
        help="Caminho para o arquivo de código-fonte a ser analisado.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Abre a interface gráfica simples em Tkinter.",
    )
    args = parser.parse_args(argv)

    if args.gui:
        launch_gui(SAMPLE_CODE)
        return 0

    if not args.arquivo:
        parser.print_help()
        return 1

    try:
        with open(args.arquivo, "r", encoding="utf-8") as fh:
            source = fh.read()
    except OSError as exc:
        print(f"Erro ao ler {args.arquivo!r}: {exc}", file=sys.stderr)
        return 1

    tokens, errors = analyze_source(source)

    for tok in tokens:
        print(tok.format_line())

    for err in errors:
        print(err, file=sys.stderr)

    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())