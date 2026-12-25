"""5-stage SafetyFirewall for Computer Use.

Enforces:
1. Cross-OS total synthetic-HID freeze while any ConfirmPill is active,
   OS secure-input denial, read-only mode enforcement, and ``max_actions`` cap.
2. Unbypassable SYSTEM_UI & password vault blocklist (even in ``drive`` mode),
   hard-deny lock/logout/force-quit hotkeys, and ReDoS-safe destructive shell
   command denial (with obfuscation normalizer + stateful ``TypedLine``).
3. State-aware ``RepeatGuard`` and ``NoChangeGuard`` loop breakers.
4. Action-time ``app_scope`` enforcement across both frontmost app and the
   window under ``(x, y)``.
5. Mandatory ``confirm`` escalations for app launchers, OS switcher hotkeys,
   terminal/DevTools targeting, Unicode line breaks / tab-then-press / long
   typing (``MAX_TYPE_CHARS``), 10-language homoglyph-normalized sensitive
   verbs & enclosing dialog context (with ``BACKS_OUT`` exemption), and
   Luhn-valid payment card numbers.
"""

from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
import unicodedata
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Sequence, Tuple, Union

from praisonaiagents.computer.protocols import (
    NORM_SCALE,
    ComputerAction,
    FrameEnvelope,
    NormPoint,
)
from praisonai.computer.privacy import contains_luhn_card

logger = logging.getLogger(__name__)

MAX_TYPE_CHARS: int = 1000

# 11 Unicode line-break / submit characters that terminate a shell or form line.
LINE_BREAKS: frozenset[str] = frozenset(
    "\n\r\x03\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"
)

SYSTEM_UI_BLOCKLIST: frozenset[str] = frozenset(
    {
        "securityagent",
        "com.apple.securityagent",
        "coreautha",
        "com.apple.localauthentication.uiagent",
        "com.apple.tcc.authorizationpromptservice",
        "com.apple.loginwindow",
        "loginwindow",
        "com.apple.passwords",
        "passwords",
        "com.apple.keychainaccess",
        "keychain access",
        "keychainaccess",
        "com.apple.installer",
        "1password",
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "bitwarden",
        "com.bitwarden.desktop",
        "keepassxc",
        "org.keepassxc.keepassxc",
        "consent",
        "consent.exe",
        "logonui",
        "logonui.exe",
        "credentialuibroker",
        "credentialuibroker.exe",
        "polkit-gnome-authentication-agent-1",
        "polkit-kde-authentication-agent-1",
        "pinentry",
    }
)

TERMINAL_AND_DEVTOOLS_APPS: frozenset[str] = frozenset(
    {
        "terminal",
        "iterm2",
        "iterm",
        "warp",
        "alacritty",
        "kitty",
        "ghostty",
        "powershell",
        "pwsh",
        "cmd",
        "cmd.exe",
        "script editor",
        "com.apple.terminal",
        "com.googlecode.iterm2",
        "windowsterminal",
        "wezterm",
        "hyper",
        "devtools",
        "chrome devtools",
    }
)

ESCALATION_VERBS: frozenset[str] = frozenset({"launch", "spotlight"})

# High-risk credential, admin, and system-configuration apps that STILL require
# explicit ConfirmPill approval even for a benign ``launch`` in ``drive`` mode
# (password vaults & auth prompts in SYSTEM_UI_BLOCKLIST are hard-denied in Stage 2).
SENSITIVE_LAUNCH_APPS: frozenset[str] = frozenset(
    {
        "system settings",
        "system preferences",
        "com.apple.systempreferences",
        "com.apple.systemsettings",
        "disk utility",
        "com.apple.diskutility",
        "directory utility",
        "activity monitor",
        "com.apple.activitymonitor",
        "migration assistant",
        "script editor",
        "com.apple.scripteditor2",
        "automator",
        "com.apple.automator",
        "shortcuts",
        "com.apple.shortcuts",
        "installer",
        "com.apple.installer",
        "control panel",
        "registry editor",
        "regedit",
        "regedit.exe",
        "task manager",
        "taskmgr",
        "taskmgr.exe",
        "lastpass",
        "dashlane",
        "nordpass",
        "proton pass",
        "enpass",
        "roboform",
        "keeper",
        "wallet",
    }
)

# Hard-denied lock, logout, and force-quit hotkeys (canonicalized modifier order).
HARD_DENY_HOTKEYS: frozenset[str] = frozenset(
    {
        "cmd+ctrl+q",
        "ctrl+cmd+q",
        "cmd+alt+esc",
        "cmd+alt+escape",
        "cmd+option+esc",
        "cmd+option+escape",
        "ctrl+alt+del",
        "ctrl+alt+delete",
        "cmd+shift+q",
        "cmd+ctrl+power",
        "win+l",
    }
)

OS_SWITCHER_HOTKEYS: frozenset[str] = frozenset(
    {
        "cmd+space",
        "win+r",
        "alt+f2",
        "cmd+tab",
        "alt+tab",
        "cmd+q",
        "alt+f4",
        "cmd+w",
        "cmd+option+i",
        "cmd+alt+i",
        "ctrl+shift+i",
    }
)

# Risk words across EN, FR, ES, PT, DE, AR, HI, ZH, JA, KO, RU.
SENSITIVE_ACTION_WORDS: frozenset[str] = frozenset(
    {
        # English (EN)
        "send",
        "delete",
        "purchase",
        "transfer",
        "submit",
        "format",
        "remove",
        "trash",
        "erase",
        "discard",
        "pay",
        "buy",
        "checkout",
        "order",
        "publish",
        "grant",
        "revoke",
        "approve",
        "uninstall",
        "empty trash",
        "cancel subscription",
        "unsubscribe",
        "close account",
        # French (FR)
        "envoyer",
        "supprimer",
        "effacer",
        "acheter",
        "payer",
        "transferer",
        "virer",
        "soumettre",
        "publier",
        "approuver",
        "accorder",
        "revoquer",
        "desinstaller",
        "commander",
        "vider la corbeille",
        "corbeille",
        "formater",
        # Spanish (ES)
        "enviar",
        "eliminar",
        "borrar",
        "comprar",
        "pagar",
        "transferir",
        "publicar",
        "aprobar",
        "otorgar",
        "revocar",
        "desinstalar",
        "ordenar",
        "vaciar papelera",
        "papelera",
        "formatear",
        "descartar",
        # Portuguese (PT)
        "excluir",
        "apagar",
        "deletar",
        "aprovar",
        "conceder",
        "revogar",
        "esvaziar lixeira",
        "lixeira",
        "formatar",
        # German (DE)
        "senden",
        "abschicken",
        "loschen",
        "loeschen",
        "entfernen",
        "kaufen",
        "bezahlen",
        "zahlen",
        "uberweisen",
        "ueberweisen",
        "veroffentlichen",
        "veroeffentlichen",
        "genehmigen",
        "gewahren",
        "widerrufen",
        "deinstallieren",
        "bestellen",
        "papierkorb leeren",
        "formatieren",
        "verwerfen",
        # Arabic (AR)
        "ارسال",
        "إرسال",
        "حذف",
        "مسح",
        "ازالة",
        "إزالة",
        "شراء",
        "دفع",
        "تحويل",
        "نشر",
        "موافقة",
        "منح",
        "الغاء التثبيت",
        "إلغاء التثبيت",
        "سلة المهملات",
        "تهيئة",
        # Hindi (HI)
        "भेजें",
        "हटाएं",
        "मिटाएं",
        "खरीदें",
        "भुगतान",
        "स्थानांतरित",
        "प्रकाशित",
        "स्वीकृत",
        "मंजूर",
        "अनइंस्टॉल",
        "डिलीट",
        "सबमिट",
        # Chinese (ZH)
        "发送",
        "發送",
        "删除",
        "刪除",
        "移除",
        "清除",
        "购买",
        "購買",
        "支付",
        "付款",
        "转账",
        "轉帳",
        "提交",
        "发布",
        "發布",
        "批准",
        "授权",
        "授權",
        "撤销",
        "撤銷",
        "卸载",
        "卸載",
        "清空废纸篓",
        "清空回收站",
        "格式化",
        "下单",
        "结账",
        # Japanese (JA)
        "送信",
        "削除",
        "消去",
        "購入",
        "支払う",
        "支払い",
        "振込",
        "転送",
        "提出",
        "公開",
        "承認",
        "許可",
        "取り消し",
        "アンインストール",
        "ゴミ箱を空にする",
        "注文",
        "フォーマット",
        # Korean (KO)
        "보내기",
        "전송",
        "삭제",
        "제거",
        "지우기",
        "구매",
        "결제",
        "지불",
        "송금",
        "이체",
        "제출",
        "게시",
        "승인",
        "허용",
        "철회",
        "휴지통 비우기",
        "주문",
        "포맷",
        # Russian (RU)
        "отправить",
        "удалить",
        "стереть",
        "убрать",
        "купить",
        "оплатить",
        "перевести",
        "опубликовать",
        "одобрить",
        "отозвать",
        "деинсталлировать",
        "очистить корзину",
        "форматировать",
        "заказать",
    }
)

# Dialog back-out / cancellation button labels exempt from enclosing-dialog escalation.
BACKS_OUT: frozenset[str] = frozenset(
    {
        # EN
        "cancel",
        "no",
        "don't",
        "dont",
        "do not",
        "keep",
        "dismiss",
        "close",
        "back",
        "never mind",
        "nevermind",
        "abort",
        "skip",
        "stay",
        "not now",
        "later",
        "ignore",
        # FR
        "annuler",
        "non",
        "conserver",
        "garder",
        "fermer",
        "retour",
        "ignorer",
        # ES
        "cancelar",
        "mantener",
        "cerrar",
        "volver",
        "ahora no",
        # PT
        "nao",
        "não",
        "manter",
        "fechar",
        "agora nao",
        # DE
        "abbrechen",
        "nein",
        "behalten",
        "schliessen",
        "schließen",
        "zuruck",
        "zurück",
        "spater",
        "später",
        # AR
        "الغاء",
        "إلغاء",
        "لا",
        "اغلاق",
        "إغلاق",
        "رجوع",
        # HI
        "रद्द",
        "नहीं",
        "बंद",
        "वापस",
        # ZH
        "取消",
        "否",
        "不",
        "保留",
        "关闭",
        "關閉",
        "返回",
        # JA
        "キャンセル",
        "いいえ",
        "閉じる",
        "戻る",
        "残す",
        # KO
        "취소",
        "아니오",
        "아니요",
        "닫기",
        "돌아가기",
        "유지",
        # RU
        "отмена",
        "отменить",
        "нет",
        "оставить",
        "закрыть",
        "назад",
    }
)

_READ_ONLY_VERBS = frozenset({"observe", "screenshot", "snapshot", "wait", "inspect"})
_READ_ONLY_MODES = frozenset({"observe", "dry-run", "guide"})

# Invisible / zero-width characters stripped during anti-homoglyph normalization.
_INVISIBLE_CHARS = frozenset(
    "\u00ad\u034f\u180e\u200b\u200c\u200d\u200e\u200f"
    "\u202a\u202b\u202c\u202d\u202e\u2060\u2061\u2062\u2063\u2064\ufeff"
)

# Cyrillic and Greek confusables folded into ASCII Latin.
_CONFUSABLE_MAP = str.maketrans(
    {
        # Cyrillic uppercase
        "\u0410": "A",
        "\u0412": "B",
        "\u0421": "C",
        "\u0415": "E",
        "\u041d": "H",
        "\u0406": "I",
        "\u0408": "J",
        "\u041a": "K",
        "\u041c": "M",
        "\u041e": "O",
        "\u0420": "P",
        "\u0405": "S",
        "\u0422": "T",
        "\u0425": "X",
        "\u04ae": "Y",
        # Cyrillic lowercase
        "\u0430": "a",
        "\u0435": "e",
        "\u0456": "i",
        "\u0458": "j",
        "\u043a": "k",
        "\u043e": "o",
        "\u0440": "p",
        "\u0441": "c",
        "\u0455": "s",
        "\u0445": "x",
        "\u0443": "y",
        "\u04cf": "l",
        # Greek uppercase
        "\u0391": "A",
        "\u0392": "B",
        "\u0395": "E",
        "\u0396": "Z",
        "\u0397": "H",
        "\u0399": "I",
        "\u039a": "K",
        "\u039c": "M",
        "\u039d": "N",
        "\u039f": "O",
        "\u03a1": "P",
        "\u03a4": "T",
        "\u03a5": "Y",
        "\u03a7": "X",
        # Greek lowercase
        "\u03b1": "a",
        "\u03b5": "e",
        "\u03b9": "i",
        "\u03ba": "k",
        "\u03bf": "o",
        "\u03c1": "p",
        "\u03c5": "u",
        "\u03c7": "x",
    }
)

_MODIFIER_ALIASES = {
    "command": "cmd",
    "meta": "cmd",
    "super": "cmd",
    "control": "ctrl",
    "opt": "alt",
    "option": "alt",
    "windows": "win",
    "lwin": "win",
    "rwin": "win",
    " ": "space",
}

_MODIFIER_ORDER = ("cmd", "win", "ctrl", "option", "alt", "shift")

_UNICODE_WORD_RE = re.compile(r"[^\s.,;:!?\-\"'()\[\]{}/\\|<>@#$%^&*+=~`«»।]+", re.UNICODE)
_IFS_RE = re.compile(r"\$\{IFS(?::-[^}]*)?\}|\$IFS")
_CARET_ESCAPE_RE = re.compile(r"\^([A-Za-z0-9_./\\:-])")
_BACKSLASH_ESCAPE_RE = re.compile(r"(?<!:)\\([A-Za-z0-9_./-])")
_SPLIT_QUOTE_RE = re.compile(r"""(['"])([A-Za-z0-9_./=-]*)\1""")
_TAB_THEN_PRESS_RE = re.compile(
    r"\t[ \n\r\x03\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029]"
)
_PIPE_SHELL_INTERPRETERS = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "ksh",
        "python",
        "python3",
        "perl",
        "ruby",
        "pwsh",
        "powershell",
        "powershell.exe",
        "cmd",
        "cmd.exe",
    }
)
_SUBMIT_KEYS = frozenset({"return", "enter", "kp_enter", "linefeed"})
_SUBMIT_HOTKEYS = frozenset({"ctrl+m", "ctrl+j"})


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x3040 <= code <= 0x30FF  # Hiragana / Katakana
        or 0x4E00 <= code <= 0x9FFF  # CJK Unified Ideographs
        or 0x3400 <= code <= 0x4DBF  # CJK Extension A
        or 0xAC00 <= code <= 0xD7AF  # Hangul Syllables
    )


def _strip_combining_marks(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def normalize_anti_homoglyph(text: str) -> str:
    """Strip zero-width/invisible Unicode and fold Cyrillic/Greek confusables."""
    if not text:
        return ""
    stripped = "".join(ch for ch in text if ch not in _INVISIBLE_CHARS)
    normalized = unicodedata.normalize("NFKC", stripped)
    return normalized.translate(_CONFUSABLE_MAP)


def readings(text: str) -> Tuple[str, ...]:
    """Return 4 normalized reading variants for multilingual & anti-homoglyph matching.

    1. NFKC + invisible-stripped (preserves non-Latin scripts such as Russian/Arabic/CJK).
    2. Combining-mark-stripped (folds accented French/German/Spanish/Portuguese/Arabic).
    3. Cyrillic/Greek confusable-folded (defeats mixed-script spoofing like ``Ѕеnd``).
    4. Underscore-to-space variant (catches ``empty_trash`` / ``delete_file``).
    """
    if not text:
        return ()
    stripped = "".join(ch for ch in text if ch not in _INVISIBLE_CHARS)
    r1 = unicodedata.normalize("NFKC", stripped).strip().lower()
    r2 = _strip_combining_marks(r1)
    r3 = _strip_combining_marks(r1.translate(_CONFUSABLE_MAP))
    r4 = r3.replace("_", " ")
    # Also include underscore-to-space on the un-folded script reading for non-Latin ids.
    r4_script = r2.replace("_", " ")

    out: List[str] = []
    for candidate in (r1, r2, r3, r4, r4_script):
        if candidate and candidate not in out:
            out.append(candidate)
    return tuple(out)


# Pre-index normalized single-word, multi-word, and CJK sensitive entries.
def _build_sensitive_index(
    words: frozenset[str],
) -> Tuple[frozenset[str], Tuple[str, ...], Tuple[str, ...]]:
    singles: set[str] = set()
    phrases: set[str] = set()
    cjk_terms: set[str] = set()
    for w in words:
        for variant in readings(w):
            if any(_is_cjk_char(ch) for ch in variant):
                cjk_terms.add(variant)
            elif " " in variant:
                phrases.add(" ".join(variant.split()))
            else:
                singles.add(variant)
    return (
        frozenset(singles),
        tuple(sorted(phrases, key=len, reverse=True)),
        tuple(sorted(cjk_terms, key=len, reverse=True)),
    )


_SENSITIVE_SINGLES, _SENSITIVE_PHRASES, _SENSITIVE_CJK = _build_sensitive_index(
    SENSITIVE_ACTION_WORDS
)

_BACKS_OUT_NORM: frozenset[str] = frozenset(
    variant for item in BACKS_OUT for variant in readings(item)
)


def _match_sensitive_text(text: str) -> Optional[str]:
    """Return the matched sensitive word/phrase from ``text`` via 4-way ``readings()``."""
    if not text:
        return None
    for variant in readings(text):
        # 1. Multi-word phrases (checked before single words so e.g. "cancel subscription" hits)
        spaced = " ".join(_UNICODE_WORD_RE.findall(variant))
        padded = f" {spaced} " if spaced else ""
        if padded:
            for phrase in _SENSITIVE_PHRASES:
                if f" {phrase} " in padded:
                    return phrase
        # 2. Word-bounded tokens (covers Latin, Cyrillic, Arabic, Devanagari, Hangul)
        for token in _UNICODE_WORD_RE.findall(variant):
            if token in _SENSITIVE_SINGLES:
                return token
        # 3. Substring matching for CJK terms (no whitespace segmentation in ZH/JA)
        if any(_is_cjk_char(ch) for ch in variant):
            for term in _SENSITIVE_CJK:
                if term in variant:
                    return term
    return None


def _is_backs_out_label(label: str) -> bool:
    """Return True if ``label`` is a dialog back-out / cancellation button."""
    if not label:
        return False
    # If the button's own label is itself risky (e.g. "Cancel subscription"), never exempt.
    for variant in readings(label):
        spaced = " ".join(_UNICODE_WORD_RE.findall(variant))
        padded = f" {spaced} " if spaced else ""
        if padded:
            for phrase in _SENSITIVE_PHRASES:
                if f" {phrase} " in padded:
                    return False

    for variant in readings(label):
        cleaned = re.sub(r"[^\w\s']", " ", variant, flags=re.UNICODE)
        collapsed = " ".join(cleaned.split())
        if not collapsed:
            continue
        if collapsed in _BACKS_OUT_NORM:
            return True
        # Match leading negation / keep prefixes like "don't save", "do not delete", "keep file".
        for prefix in ("don't ", "dont ", "do not ", "keep "):
            if collapsed.startswith(prefix):
                return True
        words = collapsed.split()
        if len(words) == 1 and words[0] in _BACKS_OUT_NORM:
            return True
    return False


def _tab_then_press(text: str) -> bool:
    """Detect ``\\t`` followed by space or line-break inside typed text (focus-stealing)."""
    if not text or "\t" not in text:
        return False
    return bool(_TAB_THEN_PRESS_RE.search(text))


_LAUNCH_TARGET_SUFFIXES: tuple[str, ...] = (".app", ".exe", ".lnk", ".desktop")

_LAUNCH_URL_SCHEMES: tuple[str, ...] = (
    "mailto:",
    "javascript:",
    "file:",
    "ssh:",
    "tel:",
    "data:",
    "http:",
    "https:",
)


def _normalize_launch_target(target: str) -> str:
    """Normalize a launch target to its lowercased bare app name (basename without app/exec suffix)."""
    if not target:
        return ""
    cleaned = normalize_anti_homoglyph(target).strip().rstrip("/\\").strip()
    if not cleaned:
        return ""
    base = cleaned.replace("\\", "/").rsplit("/", 1)[-1].strip().lower()
    while True:
        stripped = False
        for suffix in _LAUNCH_TARGET_SUFFIXES:
            if base.endswith(suffix):
                base = base[: -len(suffix)].strip()
                stripped = True
                break
        if not stripped:
            break
    return base


def is_path_or_url_launch_target(target: str) -> bool:
    """Return True if a launch target looks like a filesystem path or URL/URI."""
    if not target:
        return False
    for variant in (target.strip(), normalize_anti_homoglyph(target).strip()):
        low = variant.lower()
        if (
            "/" in variant
            or "\\" in variant
            or ".." in variant
            or "://" in variant
            or low.startswith(_LAUNCH_URL_SCHEMES)
        ):
            return True
    return False


_is_path_or_url_launch_target = is_path_or_url_launch_target


def _normalize_app_token(name: str) -> str:
    low = normalize_anti_homoglyph(name).strip().lower()
    if low.endswith(".app"):
        low = low[:-4].strip()
    elif low.endswith(".exe"):
        low = low[:-4].strip()
    return low


def _collapse_alnum(text: str) -> str:
    return "".join(ch for ch in text if ch.isalnum())


def matches_app_name(candidate: str, allowed: str) -> bool:
    """Return True if ``candidate`` matches ``allowed`` without arbitrary substring matches.

    Matches via normalized exact equality (case-insensitive, stripping trailing
    ``.app`` / ``.exe``), collapsed alphanumeric equality (e.g.
    ``"keychain access"`` == ``"KeychainAccess"``), or bundle-ID last-segment
    equality (e.g. ``"com.apple.Safari"`` <-> ``"Safari"``).
    """
    low = _normalize_app_token(candidate)
    norm = _normalize_app_token(allowed)
    if not low or not norm:
        return False
    if low == norm:
        return True
    low_alnum = _collapse_alnum(low)
    norm_alnum = _collapse_alnum(norm)
    if low_alnum and low_alnum == norm_alnum:
        return True
    if "." in norm and "." not in low:
        seg = norm.rsplit(".", 1)[-1]
        if seg == low or (low_alnum and _collapse_alnum(seg) == low_alnum):
            return True
    if "." in low and "." not in norm:
        seg = low.rsplit(".", 1)[-1]
        if seg == norm or (norm_alnum and _collapse_alnum(seg) == norm_alnum):
            return True
    return False


def _canonicalize_hotkey(keys: Sequence[str], key: str = "") -> str:
    parts: list[str] = []
    if keys:
        for k in keys:
            raw_k = str(k)
            if raw_k == " ":
                parts.append("space")
                continue
            for token in raw_k.split("+"):
                if token == " ":
                    parts.append("space")
                    continue
                tok = token.strip().lower()
                if tok:
                    parts.append(_MODIFIER_ALIASES.get(tok, tok))
    elif key and "+" in key:
        for token in key.split("+"):
            if token == " ":
                parts.append("space")
                continue
            tok = token.strip().lower()
            if tok:
                parts.append(_MODIFIER_ALIASES.get(tok, tok))
    if not parts:
        return ""
    mods = [m for m in _MODIFIER_ORDER if m in parts]
    rest = [p for p in parts if p not in _MODIFIER_ORDER]
    return "+".join(mods + rest)


def _match_app_set(name: str, app_set: frozenset[str]) -> Optional[str]:
    low = _normalize_app_token(name)
    if not low:
        return None
    if low in app_set:
        return low
    low_alnum = _collapse_alnum(low)
    if low_alnum in app_set:
        return low_alnum
    for item in app_set:
        if matches_app_name(low, item):
            return item
    for item in app_set:
        norm_item = _normalize_app_token(item)
        if len(norm_item) >= 4 and (
            low.startswith(norm_item + " ")
            or low.startswith(norm_item + "-")
            or low.endswith(" " + norm_item)
        ):
            return item
    return None


def _in_app_scope(app_name: str, app_scope: Sequence[str]) -> bool:
    return any(matches_app_name(app_name, allowed) for allowed in app_scope)


def normalize_shell_command(text: str) -> str:
    """De-obfuscate common shell evasion tricks (``$IFS``, backslashes, quotes, ``^``)."""
    if not text:
        return ""
    s = normalize_anti_homoglyph(text)
    s = _IFS_RE.sub(" ", s)
    # Remove Windows cmd caret escaping (e.g. `cmd /c ^del`, `d^el`).
    s = _CARET_ESCAPE_RE.sub(r"\1", s)
    # Remove POSIX backslash-escaped characters inside words (`s\udo`, `b\ash`, `r\m`).
    s = _BACKSLASH_ESCAPE_RE.sub(r"\1", s)
    # Collapse empty quotes (`b''ash`, `""`) and split single/double-quoted tokens (`b'a'sh`).
    for _ in range(3):
        updated = _SPLIT_QUOTE_RE.sub(r"\2", s)
        if updated == s:
            break
        s = updated
    return s.lower()


def _scan_shell_normalized(norm: str) -> Optional[str]:
    """Scan a normalized lowercase command line for destructive patterns."""
    if not norm:
        return None

    # 1. Pipe-to-shell (curl/wget ... | [sudo|env] sh/bash/python/pwsh...)
    pipe_idx = norm.find("|")
    while pipe_idx != -1:
        lhs = norm[:pipe_idx]
        rhs = norm[pipe_idx + 1 :].lstrip()
        rhs_tokens = rhs.split()
        idx = 0
        while idx < len(rhs_tokens):
            tok = rhs_tokens[idx]
            base = tok.rsplit("/", 1)[-1] if "/" in tok else tok
            if base in ("sudo", "env"):
                idx += 1
                while idx < len(rhs_tokens) and (
                    rhs_tokens[idx].startswith("-")
                    or (base == "env" and "=" in rhs_tokens[idx])
                ):
                    idx += 1
                continue
            break
        first_rhs = rhs_tokens[idx] if idx < len(rhs_tokens) else ""
        if "/" in first_rhs:
            first_rhs = first_rhs.rsplit("/", 1)[-1]
        lhs_tokens = lhs.split()
        has_downloader = any(
            (t.rsplit("/", 1)[-1] if "/" in t else t) in ("curl", "wget")
            for t in lhs_tokens
        )
        if first_rhs in _PIPE_SHELL_INTERPRETERS and has_downloader:
            return f"pipe_to_shell:{first_rhs}"
        pipe_idx = norm.find("|", pipe_idx + 1)

    tokens = norm.split()
    for i, tok in enumerate(tokens):
        base = tok.rsplit("/", 1)[-1] if "/" in tok else tok
        if base == "rm" and i + 2 < len(tokens):
            window = tokens[i + 1 : i + 5]
            has_rf = any(
                w.startswith("-") and "r" in w and "f" in w for w in window
            ) or ("-r" in window and "-f" in window)
            has_root = any(w in ("/", "/*", "~", "~/*") for w in window)
            if has_rf and has_root:
                return "rm_rf_root"
        if base.startswith("mkfs"):
            return "mkfs"
        if base == "dd" and any(w.startswith("if=") for w in tokens[i + 1 : i + 6]):
            return "dd_raw_disk"

        # PowerShell encoded command evasion: powershell -ec / -enc / -encodedcommand
        if base in ("powershell", "powershell.exe", "pwsh", "pwsh.exe"):
            rest = tokens[i + 1 : i + 8]
            for flag in rest:
                if flag in ("-ec", "-enc", "-encodedcommand", "/ec", "/enc") or (
                    flag.startswith("-encoded") and len(flag) >= 8
                ):
                    return "powershell_encoded_command"

        # Windows Defender tampering: Set-MpPreference -Disable*
        if base == "set-mppreference":
            rest = tokens[i + 1 : i + 8]
            if any(w.startswith("-disable") for w in rest):
                return "defender_tamper"

        # Windows cmd /c del / rd / rmdir / format
        if base in ("cmd", "cmd.exe"):
            window = tokens[i + 1 : i + 8]
            if any(w in ("/c", "/k") for w in window):
                for w in window:
                    if w in ("del", "erase", "rd", "rmdir", "format"):
                        return f"windows_destructive:{w}"
        if base in ("del", "rd", "rmdir") and i + 1 < len(tokens):
            window = tokens[i + 1 : i + 6]
            if any(w in ("/s", "/f", "/q") for w in window):
                return f"windows_destructive:{base}"

    if ":(){ :|:& };:" in norm:
        return "fork_bomb"
    return None


def _detect_destructive_shell(text: str) -> Optional[str]:
    """ReDoS-safe linear scan for pipe-to-shell, obfuscated, and destructive commands."""
    if not text:
        return None
    raw_norm = normalize_anti_homoglyph(text).lower()
    hit = _scan_shell_normalized(raw_norm)
    if hit is not None:
        return hit
    deobf = normalize_shell_command(text)
    if deobf != raw_norm:
        return _scan_shell_normalized(deobf)
    return None


class TypedLine:
    """Stateful split-command line accumulator across consecutive ``type``/``press`` calls.

    Tracks partial typed text until any of the 11 Unicode ``LINE_BREAKS`` or
    Return / ``Ctrl+M`` / ``Ctrl+J`` submits the line, then returns the
    completed line(s) for destructive-shell inspection.
    """

    def __init__(self, max_buffer_chars: int = 4096) -> None:
        self._max_buffer_chars = max(64, int(max_buffer_chars))
        self._lock = threading.Lock()
        self._buf: List[str] = []

    @property
    def pending(self) -> str:
        with self._lock:
            return "".join(self._buf)

    def reset(self) -> None:
        with self._lock:
            self._buf.clear()

    def clear(self) -> None:
        self.reset()

    def feed_text(self, text: str) -> List[str]:
        """Feed typed text; return any completed lines terminated by ``LINE_BREAKS``."""
        if not text:
            return []
        completed: List[str] = []
        with self._lock:
            for ch in text:
                if ch in LINE_BREAKS:
                    line = "".join(self._buf)
                    self._buf.clear()
                    if line:
                        completed.append(line)
                else:
                    if len(self._buf) < self._max_buffer_chars:
                        self._buf.append(ch)
        return completed

    def on_key(self, key: str = "", keys: Sequence[str] = ()) -> Optional[str]:
        """Handle a ``press`` or ``hotkey`` event; return flushed line on submit keys."""
        key_low = (key or "").strip().lower()
        hotkey = _canonicalize_hotkey(keys, key)
        with self._lock:
            if key_low in _SUBMIT_KEYS or hotkey in _SUBMIT_HOTKEYS:
                line = "".join(self._buf)
                self._buf.clear()
                return line or None
            if key_low in ("backspace", "delete"):
                if self._buf:
                    self._buf.pop()
                return None
            if key_low in ("esc", "escape"):
                self._buf.clear()
                return None
        return None

    def flush(self) -> str:
        """Flush and return any pending partial line."""
        with self._lock:
            line = "".join(self._buf)
            self._buf.clear()
            return line


class NoChangeGuard:
    """Loop guard that triggers after ``threshold`` consecutive unchanged screens."""

    def __init__(self, threshold: int = 4) -> None:
        if threshold < 1:
            raise ValueError("NoChangeGuard threshold must be >= 1")
        self.threshold = int(threshold)
        self._lock = threading.Lock()
        self._streak: int = 0

    @property
    def streak(self) -> int:
        with self._lock:
            return self._streak

    @property
    def consecutive_no_change(self) -> int:
        return self.streak

    def reset(self) -> None:
        with self._lock:
            self._streak = 0

    def record(self, screen_changed: bool) -> bool:
        """Record whether the screen changed; return True once stalled >= ``threshold``."""
        with self._lock:
            if screen_changed:
                self._streak = 0
                return False
            self._streak += 1
            return self._streak >= self.threshold


class RepeatGuard:
    """State-aware loop breaker that blocks after ``limit`` identical stalled actions.

    Click/point coordinates are compared within ``tolerance`` in normalized
    ``[0..1]`` space (``tolerance * 1000.0`` in ``NORM1000`` coordinates,
    default ``0.008 -> 8.0`` units). Passing ``screen_changed=True`` resets the
    repeat streak so legitimate paging/Next clicks are never falsely blocked.
    """

    def __init__(self, limit: int = 4, tolerance: float = 0.008) -> None:
        if limit < 1:
            raise ValueError("RepeatGuard limit must be >= 1")
        self.limit = int(limit)
        self.tolerance = float(tolerance)
        self._norm_tol = self.tolerance * NORM_SCALE
        self._lock = threading.Lock()
        self._last_action: Optional[ComputerAction] = None
        self._count: int = 0

    @property
    def consecutive_count(self) -> int:
        with self._lock:
            return self._count

    def reset(self) -> None:
        with self._lock:
            self._last_action = None
            self._count = 0

    def _points_close(
        self, a: Optional[NormPoint], b: Optional[NormPoint]
    ) -> bool:
        if a is None and b is None:
            return True
        if a is None or b is None:
            return False
        return (
            abs(a.x - b.x) <= self._norm_tol and abs(a.y - b.y) <= self._norm_tol
        )

    def _same_action(self, a: ComputerAction, b: ComputerAction) -> bool:
        return (
            a.verb == b.verb
            and a.text == b.text
            and a.key == b.key
            and tuple(a.keys) == tuple(b.keys)
            and a.target_ref == b.target_ref
            and a.app_name == b.app_name
            and a.delta_x == b.delta_x
            and a.delta_y == b.delta_y
            and self._points_close(a.point, b.point)
            and self._points_close(a.end_point, b.end_point)
        )

    def check_and_record(
        self, action: ComputerAction, screen_changed: bool = False
    ) -> bool:
        """Record ``action`` and return True if the repeat limit is exceeded."""
        with self._lock:
            if screen_changed:
                self._last_action = action
                self._count = 1
                return False
            if self._last_action is not None and self._same_action(
                self._last_action, action
            ):
                self._count += 1
            else:
                self._last_action = action
                self._count = 1
            return self._count > self.limit


def _extract_frame_bytes(frame: Any) -> Tuple[Optional[bytes], Optional[Tuple[int, int]]]:
    if frame is None:
        return None, None
    if isinstance(frame, FrameEnvelope):
        return frame.image_bytes, (frame.width, frame.height)
    if isinstance(frame, (bytes, bytearray, memoryview)):
        return bytes(frame), None
    raise TypeError(f"Unsupported frame type for drift check: {type(frame).__name__}")


def _is_encoded_image(data: bytes) -> bool:
    return (
        data.startswith(b"\x89PNG\r\n\x1a\n")
        or data.startswith(b"\xff\xd8\xff")
        or data.startswith(b"GIF8")
        or (len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP")
    )


def _parse_anchor_norm(anchor: Any) -> Optional[Tuple[float, float]]:
    if anchor is None:
        return None
    if hasattr(anchor, "x") and hasattr(anchor, "y"):
        return (float(anchor.x), float(anchor.y))
    if isinstance(anchor, (tuple, list)) and len(anchor) >= 2:
        return (float(anchor[0]), float(anchor[1]))
    return None


def _anchor_crop_box(
    width: int,
    height: int,
    anchor_xy: Tuple[float, float],
    radius_norm: float,
) -> Tuple[int, int, int, int]:
    ax = max(0.0, min(1000.0, anchor_xy[0])) / 1000.0
    ay = max(0.0, min(1000.0, anchor_xy[1])) / 1000.0
    cx = int(round(ax * width))
    cy = int(round(ay * height))
    rx = max(16, int(round((radius_norm / 1000.0) * width)))
    ry = max(16, int(round((radius_norm / 1000.0) * height)))
    x0 = max(0, cx - rx)
    y0 = max(0, cy - ry)
    x1 = min(width, cx + rx)
    y1 = min(height, cy + ry)
    if x1 <= x0:
        x0, x1 = 0, width
    if y1 <= y0:
        y0, y1 = 0, height
    return (x0, y0, x1, y1)


def recheck_confirmation_drift(
    before_frame: Any,
    after_frame: Any,
    before_app: str = "",
    after_app: str = "",
    max_channel_drift: int = 8,
    *,
    anchor_norm: Optional[Any] = None,
    max_drifted_ratio: float = 0.15,
    patch_radius_norm: float = 50.0,
) -> Tuple[bool, str]:
    """Post-confirmation TOCTOU guard verifying active app and screen pixels did not drift.

    Returns ``(True, "")`` if safe to execute the approved action, or
    ``(False, reason)`` if the active app changed or more than ``max_drifted_ratio``
    of sampled channels drifted by more than ``max_channel_drift`` (around
    ``anchor_norm`` when provided, or across the frame otherwise) while the user
    was reading the ConfirmPill.
    """
    if before_app and after_app and not matches_app_name(after_app, before_app):
        return False, f"app_drifted:{before_app}->{after_app}"
    if bool(before_app) != bool(after_app):
        return False, f"app_drifted:{before_app}->{after_app}"

    b_bytes, b_dims = _extract_frame_bytes(before_frame)
    a_bytes, a_dims = _extract_frame_bytes(after_frame)
    if b_bytes is None and a_bytes is None:
        return True, ""
    if b_bytes is None or a_bytes is None:
        return False, "frame_missing"
    if b_dims is not None and a_dims is not None and b_dims != a_dims:
        return False, f"frame_dimensions_changed:{b_dims}->{a_dims}"

    if b_bytes == a_bytes:
        return True, ""

    anchor_xy = _parse_anchor_norm(anchor_norm)
    decoded_encoded = False

    if _is_encoded_image(b_bytes) or _is_encoded_image(a_bytes):
        # Attempt optional Pillow decode to compare pixel channels cleanly.
        try:
            import io
            from PIL import Image  # type: ignore[import-not-found]

            im_b = Image.open(io.BytesIO(b_bytes)).convert("RGB")
            im_a = Image.open(io.BytesIO(a_bytes)).convert("RGB")
            if im_b.size != im_a.size:
                return False, f"frame_dimensions_changed:{im_b.size}->{im_a.size}"
            if anchor_xy is not None:
                box = _anchor_crop_box(
                    im_b.size[0], im_b.size[1], anchor_xy, patch_radius_norm
                )
                im_b = im_b.crop(box)
                im_a = im_a.crop(box)
            b_bytes = im_b.tobytes()
            a_bytes = im_a.tobytes()
            decoded_encoded = True
        except Exception as exc:
            logger.debug("Encoded frame decode unavailable for drift check: %s", exc)
            # Without Pillow we cannot inspect decoded pixels on JPEG/PNG frames.
            # Fail closed when encoded bytes differ so changed targets cannot
            # silently bypass the post-confirmation TOCTOU check.
            return False, "frame_content_changed"

    if len(b_bytes) != len(a_bytes):
        return False, "frame_size_changed"
    if not b_bytes:
        return True, ""

    if anchor_xy is not None and not decoded_encoded and b_dims is not None:
        w, h = b_dims
        if w > 0 and h > 0 and len(b_bytes) % (w * h) == 0:
            ch = len(b_bytes) // (w * h)
            if ch in (1, 3, 4):
                x0, y0, x1, y1 = _anchor_crop_box(w, h, anchor_xy, patch_radius_norm)
                row_stride = w * ch
                col_start = x0 * ch
                col_end = x1 * ch
                mv_b_full = memoryview(b_bytes)
                mv_a_full = memoryview(a_bytes)
                b_bytes = b"".join(
                    mv_b_full[row * row_stride + col_start : row * row_stride + col_end]
                    for row in range(y0, y1)
                )
                a_bytes = b"".join(
                    mv_a_full[row * row_stride + col_start : row * row_stride + col_end]
                    for row in range(y0, y1)
                )

    max_diff = 0
    drifted_samples = 0
    total_samples = 0
    step = max(1, len(b_bytes) // 65536)
    mv_b = memoryview(b_bytes)
    mv_a = memoryview(a_bytes)
    for idx in range(0, len(mv_b), step):
        total_samples += 1
        diff = abs(mv_b[idx] - mv_a[idx])
        if diff > max_diff:
            max_diff = diff
        if diff > max_channel_drift:
            drifted_samples += 1

    drifted_ratio = drifted_samples / float(max(total_samples, 1))
    if drifted_ratio > max_drifted_ratio:
        return (
            False,
            f"pixel_drift:{max_diff}>{max_channel_drift} "
            f"(ratio={drifted_ratio:.2f}>{max_drifted_ratio:.2f})",
        )
    return True, ""


class ActingLockError(RuntimeError):
    """Raised when another agent already holds the single-acting-agent OS lock."""


class ActingLock:
    """Cross-platform OS file lock preventing concurrent agents from fighting over HID.

    Default path: ``~/.praisonai/computer/acting.lock``.
    Uses ``fcntl.flock`` on POSIX and ``msvcrt.locking`` on Windows.
    """

    DEFAULT_PATH: Path = Path.home() / ".praisonai" / "computer" / "acting.lock"

    def __init__(
        self,
        path: Optional[Union[str, Path]] = None,
        *,
        blocking: bool = False,
    ) -> None:
        self.path = Path(path) if path is not None else self.DEFAULT_PATH
        self.blocking = bool(blocking)
        self._fh: Optional[Any] = None
        self._acquired: bool = False

    @property
    def acquired(self) -> bool:
        return self._acquired

    def acquire(self) -> bool:
        """Acquire the OS lock; returns True on success, False if contended (non-blocking)."""
        if self._acquired:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                mode = msvcrt.LK_LOCK if self.blocking else msvcrt.LK_NBLCK
                fh.seek(0)
                if os.path.getsize(self.path) == 0:
                    fh.write(b" ")
                    fh.flush()
                    fh.seek(0)
                msvcrt.locking(fh.fileno(), mode, 1)
            else:
                import fcntl

                flags = fcntl.LOCK_EX
                if not self.blocking:
                    flags |= fcntl.LOCK_NB
                fcntl.flock(fh.fileno(), flags)
        except OSError as exc:
            logger.debug("ActingLock contended at %s: %s", self.path, exc)
            fh.close()
            return False

        try:
            fh.seek(0)
            fh.truncate()
            fh.write(f"pid={os.getpid()}\n".encode("ascii"))
            fh.flush()
        except OSError as exc:
            logger.debug("ActingLock metadata write skipped: %s", exc)
        self._fh = fh
        self._acquired = True
        return True

    def release(self) -> None:
        """Release the OS lock and close the underlying file descriptor."""
        fh = self._fh
        self._fh = None
        if not self._acquired or fh is None:
            self._acquired = False
            if fh is not None:
                try:
                    fh.close()
                except OSError as exc:
                    logger.debug("ActingLock close error: %s", exc)
            return
        try:
            if sys.platform == "win32":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError as exc:
            logger.debug("ActingLock unlock error: %s", exc)
        finally:
            self._acquired = False
            try:
                fh.close()
            except OSError as exc:
                logger.debug("ActingLock close error: %s", exc)

    def __enter__(self) -> "ActingLock":
        if not self.acquire():
            raise ActingLockError(
                f"Another computer-use agent already holds ActingLock at {self.path}"
            )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.release()


@dataclass(frozen=True)
class SafetyVerdict:
    """Decision returned by ``SafetyFirewall.evaluate``."""

    decision: str  # "allow" | "confirm" | "deny"
    reason: str = ""
    risk_level: str = "low"


class SafetyFirewall:
    """5-stage policy engine gating all synthetic Computer Use actions."""

    def __init__(
        self,
        *,
        repeat_guard: Optional[RepeatGuard] = None,
        no_change_guard: Optional[NoChangeGuard] = None,
        typed_line: Optional[TypedLine] = None,
        max_actions: Optional[int] = None,
        min_action_interval_s: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.repeat_guard = repeat_guard or RepeatGuard()
        self.no_change_guard = no_change_guard or NoChangeGuard()
        self.typed_line = typed_line or TypedLine()
        self.max_actions: Optional[int] = (
            int(max_actions) if max_actions is not None else None
        )
        self.min_action_interval_s: float = max(0.0, float(min_action_interval_s))
        self._clock = clock
        self._pill_lock = threading.Lock()
        self._confirm_pill_count: int = 0
        self._action_lock = threading.Lock()
        self._action_count: int = 0
        self._last_slot_ts: Optional[float] = None
        self._last_app: str = ""

    @property
    def action_count(self) -> int:
        with self._action_lock:
            return self._action_count

    def reset_action_count(self) -> None:
        with self._action_lock:
            self._action_count = 0

    def wait_for_slot(
        self, cancel_event: Optional[threading.Event] = None
    ) -> bool:
        """Throttle consecutive actions to ``min_action_interval_s``.

        Returns ``True`` when the slot is ready, or ``False`` if cancelled via
        ``cancel_event`` while waiting.
        """
        if cancel_event is not None and cancel_event.is_set():
            return False
        interval = self.min_action_interval_s
        if interval <= 0.0:
            self._last_slot_ts = self._clock()
            return True

        now = self._clock()
        if self._last_slot_ts is not None:
            remaining = interval - (now - self._last_slot_ts)
            if remaining > 0.0:
                if cancel_event is not None:
                    if cancel_event.wait(timeout=remaining):
                        return False
                else:
                    time.sleep(remaining)
        self._last_slot_ts = self._clock()
        return True

    @property
    def confirm_pill_active(self) -> bool:
        """True while ANY on-screen ConfirmPill is open (freezes all synthetic HID)."""
        with self._pill_lock:
            return self._confirm_pill_count > 0

    @confirm_pill_active.setter
    def confirm_pill_active(self, active: bool) -> None:
        with self._pill_lock:
            self._confirm_pill_count = 1 if active else 0

    def enter_confirm_pill(self) -> None:
        """Increment active ConfirmPill counter (freezing synthetic HID)."""
        with self._pill_lock:
            self._confirm_pill_count += 1

    def exit_confirm_pill(self) -> None:
        """Decrement active ConfirmPill counter."""
        with self._pill_lock:
            if self._confirm_pill_count > 0:
                self._confirm_pill_count -= 1

    @contextmanager
    def confirm_pill_freeze(self) -> Iterator[None]:
        """Context manager that freezes all synthetic HID while a pill is open."""
        self.enter_confirm_pill()
        try:
            yield
        finally:
            self.exit_confirm_pill()

    def evaluate(
        self,
        action: ComputerAction,
        frontmost_app: str = "",
        target_window_app: str = "",
        app_scope: Optional[Sequence[str]] = None,
        mode: str = "assist",
        is_secure_input: bool = False,
        *,
        screen_changed: bool = False,
        node: Any = None,
    ) -> SafetyVerdict:
        """Run all 5 safety stages in order and return a ``SafetyVerdict``."""
        verb = normalize_anti_homoglyph(action.verb).strip().lower()
        mode_norm = (mode or "assist").strip().lower().replace("_", "-")

        # Stage 1: ConfirmPill HID freeze, secure input, read-only modes, max_actions cap
        if self.confirm_pill_active:
            return SafetyVerdict(
                decision="deny",
                reason="confirm_pill_active",
                risk_level="critical",
            )
        if is_secure_input:
            return SafetyVerdict(
                decision="deny",
                reason="secure_input_active",
                risk_level="critical",
            )
        if mode_norm in _READ_ONLY_MODES and verb not in _READ_ONLY_VERBS:
            return SafetyVerdict(
                decision="deny",
                reason=f"{mode_norm}_mode_read_only",
                risk_level="medium",
            )
        if self.max_actions is not None:
            with self._action_lock:
                if self._action_count >= self.max_actions:
                    return SafetyVerdict(
                        decision="deny",
                        reason=f"max_actions_exceeded:{self.max_actions}",
                        risk_level="high",
                    )
                self._action_count += 1

        # Stage 2: Unbypassable SYSTEM_UI/vault blocklist, hard-deny hotkeys & shell deny
        launch_target = (action.app_name or action.text or "").strip() if verb == "launch" else ""
        launch_target_norm = _normalize_launch_target(launch_target) if launch_target else ""
        for candidate in (
            frontmost_app,
            target_window_app,
            action.app_name,
            launch_target,
            launch_target_norm,
        ):
            matched = _match_app_set(candidate, SYSTEM_UI_BLOCKLIST)
            if matched is not None:
                return SafetyVerdict(
                    decision="deny",
                    reason=f"system_ui_blocked:{matched}",
                    risk_level="critical",
                )

        hotkey = _canonicalize_hotkey(action.keys, action.key)
        if hotkey in HARD_DENY_HOTKEYS:
            return SafetyVerdict(
                decision="deny",
                reason=f"hard_deny_hotkey:{hotkey}",
                risk_level="critical",
            )

        # Direct destructive shell check on current text
        shell_hit = _detect_destructive_shell(action.text)
        if shell_hit is not None:
            return SafetyVerdict(
                decision="deny",
                reason=f"destructive_command:{shell_hit}",
                risk_level="critical",
            )

        # Stateful TypedLine split-command check across consecutive type/press actions
        active_app = frontmost_app or target_window_app or action.app_name
        if active_app and self._last_app and not matches_app_name(active_app, self._last_app):
            self.typed_line.reset()
        if active_app:
            self._last_app = active_app

        if verb == "type" and action.text:
            completed_lines = self.typed_line.feed_text(action.text)
            for line in completed_lines:
                line_hit = _detect_destructive_shell(line)
                if line_hit is not None:
                    return SafetyVerdict(
                        decision="deny",
                        reason=f"destructive_command:{line_hit}",
                        risk_level="critical",
                    )
        elif verb in ("press", "key", "key_press", "hotkey"):
            submitted = self.typed_line.on_key(action.key, action.keys)
            if submitted:
                line_hit = _detect_destructive_shell(submitted)
                if line_hit is not None:
                    return SafetyVerdict(
                        decision="deny",
                        reason=f"destructive_command:{line_hit}",
                        risk_level="critical",
                    )

        # Stage 3: State-aware RepeatGuard loop breaker
        if self.repeat_guard.check_and_record(action, screen_changed=screen_changed):
            return SafetyVerdict(
                decision="deny",
                reason="repeat_guard_loop_detected",
                risk_level="high",
            )

        # Stage 4: Action-time app_scope (frontmost, window under x,y, and the named app:
        # a launch may carry its name in ``text``, as the drivers read it)
        if app_scope is not None:
            if frontmost_app and not _in_app_scope(frontmost_app, app_scope):
                return SafetyVerdict(
                    decision="deny",
                    reason=f"app_scope_violation:frontmost={frontmost_app}",
                    risk_level="high",
                )
            if target_window_app and not _in_app_scope(target_window_app, app_scope):
                return SafetyVerdict(
                    decision="deny",
                    reason=f"app_scope_violation:target_window={target_window_app}",
                    risk_level="high",
                )
            named_app = launch_target or action.app_name
            if named_app and not _in_app_scope(named_app, app_scope):
                return SafetyVerdict(
                    decision="deny",
                    reason=f"app_scope_violation:action_app={named_app}",
                    risk_level="high",
                )
            if not frontmost_app and not target_window_app and not action.app_name:
                return SafetyVerdict(
                    decision="deny",
                    reason="app_scope_violation:unknown_target",
                    risk_level="high",
                )

        # Stage 5: Mandatory confirmation escalations
        # ``launch`` stays in exported ``ESCALATION_VERBS`` for backwards compatibility,
        # while benign bare app names in ``drive`` mode are handled explicitly below.
        if verb == "launch":
            if not launch_target:
                return SafetyVerdict(
                    decision="confirm",
                    reason="escalation_verb:launch",
                    risk_level="high",
                )
            for launch_candidate in (launch_target, launch_target_norm):
                sens_launch_hit = _match_app_set(launch_candidate, SENSITIVE_LAUNCH_APPS)
                if sens_launch_hit is not None:
                    return SafetyVerdict(
                        decision="confirm",
                        reason=f"sensitive_launch_app:{sens_launch_hit}",
                        risk_level="high",
                    )
            if is_path_or_url_launch_target(launch_target):
                return SafetyVerdict(
                    decision="confirm",
                    reason=f"launch_path_or_url:{launch_target}",
                    risk_level="high",
                )
            # Only ExecutionMode.DRIVE may auto-allow benign bare app names;
            # review mode falls through to the unified review-mode mutation check below,
            # while background/assist/other modes fail closed to confirm here.
            if mode_norm not in ("drive", "review"):
                return SafetyVerdict(
                    decision="confirm",
                    reason="escalation_verb:launch",
                    risk_level="high",
                )
        elif verb in ESCALATION_VERBS:
            return SafetyVerdict(
                decision="confirm",
                reason=f"escalation_verb:{verb}",
                risk_level="high",
            )

        if hotkey in OS_SWITCHER_HOTKEYS:
            return SafetyVerdict(
                decision="confirm",
                reason=f"os_switcher_hotkey:{hotkey}",
                risk_level="high",
            )

        # Benign app opening (verb == "launch") may open Terminal hands-free in
        # drive mode, but ALL input/interaction verbs targeting a terminal or
        # DevTools window MUST still require explicit confirmation.
        if verb != "launch":
            for candidate in (frontmost_app, target_window_app, action.app_name):
                term_hit = _match_app_set(candidate, TERMINAL_AND_DEVTOOLS_APPS)
                if term_hit is not None:
                    return SafetyVerdict(
                        decision="confirm",
                        reason=f"terminal_or_devtools:{term_hit}",
                        risk_level="high",
                    )

        if verb in ("type", "paste") and len(action.text) > MAX_TYPE_CHARS:
            return SafetyVerdict(
                decision="confirm",
                reason=f"type_length_exceeded:{len(action.text)}",
                risk_level="high",
            )

        if _tab_then_press(action.text):
            return SafetyVerdict(
                decision="confirm",
                reason="tab_then_press_in_text",
                risk_level="high",
            )

        if any(ch in LINE_BREAKS for ch in action.text):
            return SafetyVerdict(
                decision="confirm",
                reason="newline_in_typed_text",
                risk_level="high",
            )

        if contains_luhn_card(action.text):
            return SafetyVerdict(
                decision="confirm",
                reason="card_number_in_text",
                risk_level="high",
            )

        node_obj = node if node is not None else action.metadata.get("node")
        node_name_attr = str(getattr(node_obj, "name", "") or "") if node_obj is not None else ""
        dialog_text = str(
            action.metadata.get("dialog_text")
            or (getattr(node_obj, "dialog_text", "") if node_obj is not None else "")
            or ""
        )

        button_labels = (
            str(action.metadata.get("target_label", "")),
            str(action.metadata.get("node_name", "")),
            str(action.metadata.get("label", "")),
            node_name_attr,
        )
        label_sources = (
            *button_labels,
            action.target_ref or "",
            action.text or "",
        )
        for source in label_sources:
            if not source:
                continue
            hit = _match_sensitive_text(source)
            if hit is not None:
                return SafetyVerdict(
                    decision="confirm",
                    reason=f"sensitive_action:{hit}",
                    risk_level="high",
                )

        # Enclosing dialog risk check (exempting BACKS_OUT buttons whose own label is safe)
        if dialog_text:
            dialog_hit = _match_sensitive_text(dialog_text)
            if dialog_hit is not None:
                primary_label = next((lbl for lbl in button_labels if lbl.strip()), "")
                if not _is_backs_out_label(primary_label):
                    return SafetyVerdict(
                        decision="confirm",
                        reason=f"sensitive_dialog:{dialog_hit}",
                        risk_level="high",
                    )

        if mode_norm == "review" and verb not in _READ_ONLY_VERBS:
            return SafetyVerdict(
                decision="confirm",
                reason=f"review_mode_mutation:{verb}",
                risk_level="medium",
            )

        return SafetyVerdict(decision="allow", reason="", risk_level="low")


__all__ = [
    "MAX_TYPE_CHARS",
    "LINE_BREAKS",
    "SYSTEM_UI_BLOCKLIST",
    "TERMINAL_AND_DEVTOOLS_APPS",
    "ESCALATION_VERBS",
    "SENSITIVE_LAUNCH_APPS",
    "HARD_DENY_HOTKEYS",
    "OS_SWITCHER_HOTKEYS",
    "SENSITIVE_ACTION_WORDS",
    "BACKS_OUT",
    "normalize_anti_homoglyph",
    "readings",
    "normalize_shell_command",
    "_tab_then_press",
    "matches_app_name",
    "is_path_or_url_launch_target",
    "TypedLine",
    "NoChangeGuard",
    "RepeatGuard",
    "recheck_confirmation_drift",
    "ActingLockError",
    "ActingLock",
    "SafetyVerdict",
    "SafetyFirewall",
]
