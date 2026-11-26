#!/usr/bin/env python3
"""
Analisador léxico da MiniLang: AFD dirigido por tabela de transição (sem regex).

AFD = (Q, Σ, δ, q0, F): Q são as chaves de DELTA; Σ são classes de caracteres
("L" = letra ou "_", "D" = dígito, ou o próprio símbolo); δ é DELTA; q0 é "START";
F é FINAL. Cada token é o maior prefixo aceito pelo autômato (maximal munch).
"""
from __future__ import annotations

import argparse
import string
import sys
from bisect import bisect_right
from typing import NamedTuple

KEYWORDS = set("se senao enquanto para inteiro real retorna verdadeiro falso escreva leia".split())
LETTERS, DIGITS = set(string.ascii_letters + "_"), set(string.digits)
SPACES, DELIMS = " \t\n", "(){}[];,:"
SYNC = SPACES + DELIMS  # pontos onde a recuperação de erro volta a sincronizar

# δ: estado -> {classe do caractere -> próximo estado}. A chave None vale para "qualquer outro".
DELTA = {
    "START": {"L": "IDENT", "D": "INT", "/": "SLASH", "&": "AMP", "|": "PIPE",
              **dict.fromkeys(SPACES, "SPACE"), **dict.fromkeys("+-*%", "OP"),
              **dict.fromkeys("=<>!", "OP_EQ"), **dict.fromkeys(DELIMS, "DELIM")},
    "SPACE": dict.fromkeys(SPACES, "SPACE"),
    "IDENT": {"L": "IDENT", "D": "IDENT"},
    "INT": {"D": "INT", ".": "REAL_DOT", "L": "BAD_INT"},               # 12   12.   12a
    "REAL_DOT": {"D": "REAL_FRAC"},
    "REAL_FRAC": {"D": "REAL_FRAC", ".": "BAD_REAL", "L": "BAD_REAL"},  # 3.14  3.1.4  3.1f
    "BAD_INT": {"L": "BAD_INT", "D": "BAD_INT"},
    "BAD_REAL": {"L": "BAD_REAL", "D": "BAD_REAL", ".": "BAD_REAL"},
    "SLASH": {"/": "LINE_COMMENT", "*": "BLOCK_COMMENT"},
    "LINE_COMMENT": {"\n": "COMMENT_END", None: "LINE_COMMENT"},
    "BLOCK_COMMENT": {"*": "BLOCK_STAR", None: "BLOCK_COMMENT"},
    "BLOCK_STAR": {"/": "COMMENT_END", "*": "BLOCK_STAR", None: "BLOCK_COMMENT"},
    "OP_EQ": {"=": "OP2"},  # == != <= >=
    "AMP": {"&": "OP2"},    # &&
    "PIPE": {"|": "OP2"},   # ||
}

# F: estados finais -> tipo do token (None = reconhecido, mas descartado).
FINAL = {
    "IDENT": "IDENTIFIER", "INT": "INT_LITERAL", "REAL_FRAC": "REAL_LITERAL", "DELIM": "DELIMITER",
    "SLASH": "OPERATOR", "OP": "OPERATOR", "OP_EQ": "OPERATOR", "OP2": "OPERATOR",
    "SPACE": None, "LINE_COMMENT": None, "COMMENT_END": None,
}

# Estados não finais em que o AFD pode travar -> mensagem ({!r} recebe o lexema lido).
# Travar em START/AMP/PIPE significa símbolo fora do alfabeto (tratado em analyze_source).
UNCLOSED = "comentário de bloco '/*' não fechado até o fim do arquivo"
ERRORS = {
    "REAL_DOT": "número real malformado {!r} (esperado dígito após '.')",
    "BAD_INT": "número malformado {!r} (caractere alfabético inesperado em literal numérico)",
    "BAD_REAL": "número real malformado {!r}",
    "BLOCK_COMMENT": UNCLOSED,
    "BLOCK_STAR": UNCLOSED,
}
MARK = {"REAL_DOT", "BAD_INT", "BAD_REAL"}  # entrar nesses estados fixa a coluna apontada no erro


class Token(NamedTuple):
    token_type: str
    lexeme: str
    line: int
    column: int

    def __str__(self) -> str:
        return f"[{self.line}:{self.column}] {self.token_type:<12} -> {self.lexeme!r}"


def classify(ch: str) -> str:
    """Classe do caractere no alfabeto do AFD."""
    return "L" if ch in LETTERS else "D" if ch in DIGITS else ch


def run_dfa(src: str, i: int) -> tuple[str, int, int]:
    """Parte de START em src[i] e segue δ enquanto houver transição.

    Devolve (estado em que parou, índice em que parou, índice a apontar se for erro).
    """
    state, j, mark = "START", i, i
    while j < len(src):
        row = DELTA.get(state, {})
        nxt = row.get(classify(src[j]), row.get(None))
        if nxt is None:
            break
        if nxt in MARK and nxt != state:
            mark = j
        state, j = nxt, j + 1
    return state, j, mark


def analyze_source(source: str) -> tuple[list[Token], list[str]]:
    """Analisa o código-fonte e devolve (tokens, mensagens de erro)."""
    src = source.replace("\r\n", "\n").replace("\r", "\n")
    starts = [0] + [k + 1 for k, ch in enumerate(src) if ch == "\n"]  # início de cada linha

    def pos(k: int) -> tuple[int, int]:
        line = bisect_right(starts, k)
        return line, k - starts[line - 1] + 1

    tokens: list[Token] = []
    errors: list[str] = []
    i = 0
    while i < len(src):
        state, j, mark = run_dfa(src, i)
        lexeme = src[i:j]
        if state in FINAL:
            kind = FINAL[state]
            if kind == "IDENTIFIER" and lexeme in KEYWORDS:
                kind = "KEYWORD"
            if kind:
                tokens.append(Token(kind, lexeme, *pos(i)))
        else:
            if state in ERRORS:
                msg = ERRORS[state].format(lexeme)
            else:  # nenhum token começa aqui: consome só o símbolo
                j, msg = i + 1, f"símbolo inválido {src[i]!r}"
            line, col = pos(mark)
            errors.append(f"Erro léxico na linha {line}, coluna {col}: {msg}")
            while j < len(src) and src[j] not in SYNC:  # recuperação: ressincroniza
                j += 1
        i = j
    tokens.append(Token("EOF", "EOF", *pos(len(src))))
    return tokens, errors


def launch_gui(initial_code: str = "") -> None:
    """Interface Tkinter mínima: editor, botões Abrir/Analisar e caixa de saída."""
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext

    root = tk.Tk()
    root.title("Analisador Léxico (AFD) - MiniLang")
    root.geometry("920x600")
    bar = tk.Frame(root, padx=8, pady=6)
    bar.pack(fill=tk.X)
    editor = scrolledtext.ScrolledText(root, height=14, font=("Consolas", 11), undo=True)
    output = scrolledtext.ScrolledText(root, height=12, font=("Consolas", 10))
    for box in (editor, output):
        box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 6))
    editor.insert("1.0", initial_code)

    def analyze() -> None:
        tokens, errors = analyze_source(editor.get("1.0", tk.END))
        lines = ["=== TOKENS RECONHECIDOS ===", *map(str, tokens), ""]
        lines += ["=== ERROS LÉXICOS ===", *errors] if errors else ["Nenhum erro léxico encontrado."]
        output.delete("1.0", tk.END)
        output.insert(tk.END, "\n".join(lines) + "\n")

    def open_file() -> None:
        path = filedialog.askopenfilename(title="Selecionar arquivo de código-fonte")
        if path:
            try:
                with open(path, encoding="utf-8") as fh:
                    text = fh.read()
            except (OSError, UnicodeError) as exc:
                messagebox.showerror("Erro ao abrir arquivo", str(exc))
            else:
                editor.delete("1.0", tk.END)
                editor.insert("1.0", text)

    tk.Button(bar, text="Abrir Arquivo", command=open_file).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(bar, text="Analisar Léxico", command=analyze).pack(side=tk.LEFT)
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analisador léxico baseado em AFD para a mini-linguagem MiniLang."
    )
    parser.add_argument("arquivo", nargs="?", help="Caminho para o arquivo de código-fonte a ser analisado.")
    parser.add_argument("--gui", action="store_true", help="Abre a interface gráfica simples em Tkinter.")
    args = parser.parse_args()

    if args.gui:
        launch_gui(SAMPLE_CODE)
        return 0
    if not args.arquivo:
        parser.print_help()
        return 1
    try:
        with open(args.arquivo, encoding="utf-8") as fh:
            source = fh.read()
    except OSError as exc:
        print(f"Erro ao ler {args.arquivo!r}: {exc}", file=sys.stderr)
        return 1

    tokens, errors = analyze_source(source)
    print(*tokens, sep="\n")
    if errors:
        print(*errors, sep="\n", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
    