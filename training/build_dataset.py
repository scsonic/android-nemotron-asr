#!/usr/bin/env python3
"""
Build a balanced 4-track multilingual + code-switching + cross-lingual phonetic
transliteration dataset for fine-tuning Nemotron 3.5 ASR Streaming 0.6B with
native 128-dim Multi-Hot `prompt_mask` allowlist conditioning.

Tracks:
  1. Multi-Hot Allowlist Preservation (ZH, EN, JA, DE, FR, KO, ES, RU)
  2. Intra-Utterance Code-Switching (JA+EN, ZH+EN, DE+EN, FR+EN)
  3. Cross-Lingual Phonetic / Romanized Transliteration (NEVER semantic translation!):
       - JA audio + EN/DE/FR allowlist -> Hepburn romanization (e.g. "moshi moshi")
       - JA audio + ZH allowlist       -> Chinese phonetic syllables (e.g. "莫西莫西")
       - ZH audio + EN/DE/FR allowlist -> Pinyin romanization (e.g. "ni hao")
       - ZH audio + JA allowlist       -> Katakana phonetic syllables (e.g. "ニーハオ")
       - EN/DE/FR audio + JA allowlist -> Katakana phonetic approximation
       - EN/DE/FR audio + ZH allowlist -> Chinese phonetic approximation
       - Near-homophone bank ("moshi", "camera", "hotel", "taxi", "coffee", ...)
"""

import asyncio
import json
import os
import random
import re
import subprocess
from pathlib import Path

import edge_tts
import pykakasi
from pypinyin import lazy_pinyin

OUT_ROOT = Path("/content/multihot_data")
WAV_DIR = OUT_ROOT / "wavs"
WAV_DIR.mkdir(parents=True, exist_ok=True)

random.seed(42)
KKS = pykakasi.kakasi()

VOICES = {
    "en-US": ["en-US-AriaNeural", "en-US-GuyNeural"],
    "ja-JP": ["ja-JP-NanamiNeural", "ja-JP-KeitaNeural"],
    "zh-CN": ["zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"],
    "de-DE": ["de-DE-KatjaNeural", "de-DE-ConradNeural"],
    "fr-FR": ["fr-FR-DeniseNeural", "fr-FR-HenriNeural"],
    "ko-KR": ["ko-KR-SunHiNeural"],
    "es-ES": ["es-ES-ElviraNeural"],
    "ru-RU": ["ru-RU-SvetlanaNeural"],
}

# --- Phonetic Transliteration Helpers (STRICTLY PHONETIC, ZERO TRANSLATION) ---

def ja_to_romaji(text: str) -> str:
    parts = [item["hepburn"] for item in KKS.convert(text)]
    s = " ".join(p.strip() for p in parts if p.strip())
    s = re.sub(r"\s+", " ", s).strip()
    return s

# Romaji syllable -> Chinese phonetic character (approximating Japanese sound)
ROMAJI_TO_ZH = {
    "a": "阿", "i": "伊", "u": "乌", "e": "埃", "o": "奥",
    "ka": "卡", "ki": "基", "ku": "库", "ke": "凯", "ko": "科",
    "sa": "萨", "shi": "西", "si": "西", "su": "苏", "se": "塞", "so": "索",
    "ta": "塔", "chi": "奇", "ti": "提", "tsu": "茨", "tu": "图", "te": "特", "to": "托",
    "na": "纳", "ni": "尼", "nu": "努", "ne": "内", "no": "诺",
    "ha": "哈", "hi": "希", "fu": "福", "hu": "胡", "he": "赫", "ho": "霍",
    "ma": "马", "mi": "米", "mu": "姆", "me": "梅", "mo": "莫",
    "ya": "亚", "yu": "尤", "yo": "约",
    "ra": "拉", "ri": "里", "ru": "鲁", "re": "雷", "ro": "罗",
    "wa": "瓦", "wo": "沃", "n": "恩",
    "ga": "加", "gi": "吉", "gu": "古", "ge": "盖", "go": "戈",
    "za": "扎", "ji": "吉", "zi": "兹", "zu": "祖", "ze": "泽", "zo": "佐",
    "da": "达", "de": "德", "do": "多",
    "ba": "巴", "bi": "比", "bu": "布", "be": "贝", "bo": "博",
    "pa": "帕", "pi": "皮", "pu": "普", "pe": "佩", "po": "波",
    "kya": "卡", "kyu": "丘", "kyo": "京", "sha": "沙", "shu": "舒", "sho": "肖",
    "cha": "查", "chu": "丘", "cho": "乔", "nya": "尼亚", "nyu": "纽", "nyo": "尼奥",
    "rya": "利亚", "ryu": "琉", "ryo": "廖", "gya": "加", "gyu": "古", "gyo": "戈",
    "ja": "贾", "ju": "朱", "jo": "乔", "bya": "比亚", "byu": "比尤", "pyo": "皮奥",
}

def romaji_to_zh(romaji: str) -> str:
    s = re.sub(r"[^a-zA-Z\s]", "", romaji).lower()
    out = []
    for word in s.split():
        i = 0
        while i < len(word):
            matched = False
            for L in (3, 2, 1):
                chunk = word[i:i+L]
                if chunk in ROMAJI_TO_ZH:
                    out.append(ROMAJI_TO_ZH[chunk])
                    i += L
                    matched = True
                    break
            if not matched:
                i += 1
    return "".join(out)

def zh_to_pinyin(text: str) -> str:
    py = lazy_pinyin(text)
    cleaned = [re.sub(r"[^a-zA-Z0-9]", "", p) for p in py]
    return " ".join(p for p in cleaned if p)

# Pinyin -> Katakana phonetic approximation
PINYIN_TO_KANA = {
    "ni": "ニー", "hao": "ハオ", "wo": "ウォ", "men": "メン", "jin": "ジン",
    "tian": "ティエン", "de": "ダ", "ce": "ツァ", "shi": "シー", "zai": "ザイ",
    "ben": "ベン", "di": "ディー", "she": "シェ", "bei": "ベイ", "shang": "シャン",
    "yun": "ユン", "xing": "シン", "fei": "フェイ", "chang": "チャン", "liu": "リウ",
    "ka": "カー", "qu": "チュー", "jiu": "ジウ", "dian": "ディエン", "qing": "チン",
    "bang": "バン", "mai": "マイ", "yi": "イー", "chu": "チュー", "zu": "ズー",
    "che": "チャー", "ran": "ラン", "hou": "ホウ", "jiao": "ジャオ", "liang": "リャン",
    "ming": "ミン", "xia": "シャー", "wu": "ウー", "san": "サン", "tai": "タイ",
    "tao": "タオ", "lun": "ルン", "xin": "シン", "chan": "チャン", "pin": "ピン",
    "li": "リー", "xian": "シエン", "yu": "ユー", "yin": "イン", "bie": "ビエ",
    "mo": "モー", "shi2": "シー", "xi": "シー", "tong": "トン", "kai": "カイ",
    "qi": "チー", "dong": "ドン", "wan": "ワン", "cheng": "チェン", "xie": "シエ",
    "zai2": "ザイ", "jian": "ジエン", "zao": "ザオ", "an": "アン", "zhong": "ジョン",
    "wen": "ウェン", "ying": "イン", "ri": "リー", "fa": "ファー", "ke": "カー",
    "yi2": "イー", "shu": "シュー", "ju": "ジュー", "ce2": "ツァ", "gong": "ゴン",
    "zuo": "ズオ", "hui": "フイ", "yi3": "イー", "ge": "ガー", "ren": "レン",
    "he": "ハー", "bu": "ブー", "yao": "ヤオ", "yong": "ヨン", "lai": "ライ",
    "bu2": "ブー", "shu2": "シュー", "zhe": "ジャー", "mo2": "モー", "xing2": "シン",
    "da": "ダー", "jia": "ジャー", "dui": "ドゥイ", "le": "ラー", "ma": "マー",
    "ba": "バー", "na": "ナー", "shuo": "シュオ", "hua": "ホワ", "ting": "ティン",
}

def zh_to_kana(text: str) -> str:
    py = lazy_pinyin(text)
    out = []
    for p in py:
        p = re.sub(r"[^a-z]", "", p.lower())
        if not p:
            continue
        if p in PINYIN_TO_KANA:
            out.append(PINYIN_TO_KANA[p])
        else:
            # Fallback syllable approximation
            out.append(PINYIN_TO_KANA.get(p[:2], "ア"))
    return "".join(out)

# --- Curated Seed Sentences & Near-Homophones ---

# Exact phonetic cross-lingual bank: (concept, spoken_lang, spoken_text, phonetic_map)
HOMOPHONE_BANK = [
    ("moshi", "ja-JP", "もしもし", {"ja-JP": "もしもし", "en-US": "moshi moshi", "de-DE": "moschi moschi", "fr-FR": "moshi moshi", "zh-CN": "莫西莫西"}),
    ("moshi_hello", "ja-JP", "もしもし、テストです", {"ja-JP": "もしもし、テストです", "en-US": "moshi moshi tesuto desu", "de-DE": "moschi moschi tesuto desu", "fr-FR": "moshi moshi tesuto desu", "zh-CN": "莫西莫西特苏托德苏"}),
    ("moshi_en", "en-US", "moshi moshi", {"ja-JP": "もしもし", "en-US": "moshi moshi", "de-DE": "moschi moschi", "fr-FR": "moshi moshi", "zh-CN": "莫西莫西"}),
    ("camera_ja", "ja-JP", "カメラ", {"ja-JP": "カメラ", "en-US": "camera", "de-DE": "Kamera", "fr-FR": "caméra", "zh-CN": "卡梅拉"}),
    ("camera_en", "en-US", "camera", {"ja-JP": "カメラ", "en-US": "camera", "de-DE": "Kamera", "fr-FR": "caméra", "zh-CN": "卡梅拉"}),
    ("camera_de", "de-DE", "Kamera", {"ja-JP": "カメラ", "en-US": "camera", "de-DE": "Kamera", "fr-FR": "caméra", "zh-CN": "卡梅拉"}),
    ("camera_fr", "fr-FR", "caméra", {"ja-JP": "カメラ", "en-US": "camera", "de-DE": "Kamera", "fr-FR": "caméra", "zh-CN": "卡梅拉"}),
    ("hotel_ja", "ja-JP", "ホテル", {"ja-JP": "ホテル", "en-US": "hotel", "de-DE": "Hotel", "fr-FR": "hôtel", "zh-CN": "霍特尔"}),
    ("hotel_en", "en-US", "hotel", {"ja-JP": "ホテル", "en-US": "hotel", "de-DE": "Hotel", "fr-FR": "hôtel", "zh-CN": "霍特尔"}),
    ("hotel_de", "de-DE", "Hotel", {"ja-JP": "ホテル", "en-US": "hotel", "de-DE": "Hotel", "fr-FR": "hôtel", "zh-CN": "霍特尔"}),
    ("hotel_fr", "fr-FR", "hôtel", {"ja-JP": "ホテル", "en-US": "hotel", "de-DE": "Hotel", "fr-FR": "hôtel", "zh-CN": "霍特尔"}),
    ("taxi_ja", "ja-JP", "タクシー", {"ja-JP": "タクシー", "en-US": "taxi", "de-DE": "Taxi", "fr-FR": "taxi", "zh-CN": "塔克西"}),
    ("taxi_en", "en-US", "taxi", {"ja-JP": "タクシー", "en-US": "taxi", "de-DE": "Taxi", "fr-FR": "taxi", "zh-CN": "塔克西"}),
    ("taxi_de", "de-DE", "Taxi", {"ja-JP": "タクシー", "en-US": "taxi", "de-DE": "Taxi", "fr-FR": "taxi", "zh-CN": "塔克西"}),
    ("taxi_fr", "fr-FR", "taxi", {"ja-JP": "タクシー", "en-US": "taxi", "de-DE": "Taxi", "fr-FR": "taxi", "zh-CN": "塔克西"}),
    ("cafe_ja", "ja-JP", "カフェ", {"ja-JP": "カフェ", "en-US": "cafe", "de-DE": "Café", "fr-FR": "café", "zh-CN": "咖啡"}),
    ("cafe_en", "en-US", "cafe", {"ja-JP": "カフェ", "en-US": "cafe", "de-DE": "Café", "fr-FR": "café", "zh-CN": "咖啡"}),
    ("cafe_de", "de-DE", "Kaffee", {"ja-JP": "カフェ", "en-US": "coffee", "de-DE": "Kaffee", "fr-FR": "café", "zh-CN": "咖啡"}),
    ("cafe_fr", "fr-FR", "café", {"ja-JP": "カフェ", "en-US": "cafe", "de-DE": "Café", "fr-FR": "café", "zh-CN": "咖啡"}),
    ("cafe_zh", "zh-CN", "咖啡", {"ja-JP": "カフェ", "en-US": "ka fei", "de-DE": "Kaffee", "fr-FR": "café", "zh-CN": "咖啡"}),
    ("menu_en", "en-US", "menu", {"ja-JP": "メニュー", "en-US": "menu", "de-DE": "Menü", "fr-FR": "menu", "zh-CN": "梅纽"}),
    ("menu_ja", "ja-JP", "メニュー", {"ja-JP": "メニュー", "en-US": "menu", "de-DE": "Menü", "fr-FR": "menu", "zh-CN": "梅纽"}),
    ("radio_en", "en-US", "radio", {"ja-JP": "ラジオ", "en-US": "radio", "de-DE": "Radio", "fr-FR": "radio", "zh-CN": "拉迪奥"}),
    ("radio_de", "de-DE", "Radio", {"ja-JP": "ラジオ", "en-US": "radio", "de-DE": "Radio", "fr-FR": "radio", "zh-CN": "拉迪奥"}),
    ("pizza_en", "en-US", "pizza", {"ja-JP": "ピザ", "en-US": "pizza", "de-DE": "Pizza", "fr-FR": "pizza", "zh-CN": "披萨"}),
    ("pizza_ja", "ja-JP", "ピザ", {"ja-JP": "ピザ", "en-US": "pizza", "de-DE": "Pizza", "fr-FR": "pizza", "zh-CN": "披萨"}),
    ("choco_en", "en-US", "chocolate", {"ja-JP": "チョコレート", "en-US": "chocolate", "de-DE": "Schokolade", "fr-FR": "chocolat", "zh-CN": "巧克力"}),
    ("choco_ja", "ja-JP", "チョコレート", {"ja-JP": "チョコレート", "en-US": "chokoreto", "de-DE": "Schokolade", "fr-FR": "chocolat", "zh-CN": "巧克力"}),
    ("banana_en", "en-US", "banana", {"ja-JP": "バナナ", "en-US": "banana", "de-DE": "Banane", "fr-FR": "banane", "zh-CN": "巴纳纳"}),
    ("banana_ja", "ja-JP", "バナナ", {"ja-JP": "バナナ", "en-US": "banana", "de-DE": "Banane", "fr-FR": "banane", "zh-CN": "巴纳纳"}),
    ("sofa_zh", "zh-CN", "沙发", {"ja-JP": "ソファ", "en-US": "sofa", "de-DE": "Sofa", "fr-FR": "sofa", "zh-CN": "沙发"}),
    ("sofa_en", "en-US", "sofa", {"ja-JP": "ソファ", "en-US": "sofa", "de-DE": "Sofa", "fr-FR": "sofa", "zh-CN": "沙发"}),
    ("guitar_en", "en-US", "guitar", {"ja-JP": "ギター", "en-US": "guitar", "de-DE": "Gitarre", "fr-FR": "guitare", "zh-CN": "吉他"}),
    ("guitar_zh", "zh-CN", "吉他", {"ja-JP": "ギター", "en-US": "guitar", "de-DE": "Gitarre", "fr-FR": "guitare", "zh-CN": "吉他"}),
    ("test_en", "en-US", "system test start", {"ja-JP": "システムテストスタート", "en-US": "system test start", "de-DE": "System Test Start", "fr-FR": "système test start", "zh-CN": "西斯特姆特斯特斯塔特"}),
    ("test_ja", "ja-JP", "システムテストスタート", {"ja-JP": "システムテストスタート", "en-US": "system test start", "de-DE": "System Test Start", "fr-FR": "système test start", "zh-CN": "西斯特姆特斯特斯塔特"}),
    ("tokyo_ja", "ja-JP", "東京", {"ja-JP": "東京", "en-US": "tokyo", "de-DE": "Tokio", "fr-FR": "Tokyo", "zh-CN": "东京"}),
    ("tokyo_en", "en-US", "Tokyo", {"ja-JP": "東京", "en-US": "Tokyo", "de-DE": "Tokio", "fr-FR": "Tokyo", "zh-CN": "东京"}),
    ("paris_fr", "fr-FR", "Paris", {"ja-JP": "パリ", "en-US": "Paris", "de-DE": "Paris", "fr-FR": "Paris", "zh-CN": "巴黎"}),
    ("berlin_de", "de-DE", "Berlin", {"ja-JP": "ベルリン", "en-US": "Berlin", "de-DE": "Berlin", "fr-FR": "Berlin", "zh-CN": "柏林"}),
    ("arigatou_ja", "ja-JP", "ありがとうございます", {"ja-JP": "ありがとうございます", "en-US": "arigatou gozaimasu", "de-DE": "arigatou gozaimasu", "fr-FR": "arigatou gozaimasu", "zh-CN": "阿里嘎多戈扎伊马苏"}),
    ("ohayou_ja", "ja-JP", "おはようございます", {"ja-JP": "おはようございます", "en-US": "ohayou gozaimasu", "de-DE": "ohayou gozaimasu", "fr-FR": "ohayou gozaimasu", "zh-CN": "奥哈约戈扎伊马苏"}),
    ("konnichiwa_ja", "ja-JP", "こんにちは、元気ですか", {"ja-JP": "こんにちは、元気ですか", "en-US": "konnichiwa genki desu ka", "de-DE": "konnichiwa genki desu ka", "fr-FR": "konnichiwa genki desu ka", "zh-CN": "科恩尼奇瓦根基德苏卡"}),
    ("sayonara_ja", "ja-JP", "さようなら、また明日", {"ja-JP": "さようなら、また明日", "en-US": "sayounara mata ashita", "de-DE": "sayounara mata ashita", "fr-FR": "sayounara mata ashita", "zh-CN": "萨约纳拉马塔阿西塔"}),
    ("nihao_zh", "zh-CN", "你好，请问现在几点", {"ja-JP": "ニーハオチンウェンシエンザイジーディエン", "en-US": "ni hao qing wen xian zai ji dian", "de-DE": "ni hao qing wen xian zai ji dian", "fr-FR": "ni hao qing wen xian zai ji dian", "zh-CN": "你好，请问现在几点"}),
    ("xiexie_zh", "zh-CN", "谢谢大家的支持", {"ja-JP": "シエシエダージャーダジーチー", "en-US": "xie xie da jia de zhi chi", "de-DE": "xie xie da jia de zhi chi", "fr-FR": "xie xie da jia de zhi chi", "zh-CN": "谢谢大家的支持"}),
]

SINGLE_SENTENCES = {
    "en-US": [
        "The weather is sunny and warm in California today.",
        "Please send me the updated project schedule before noon.",
        "Speech recognition runs offline on the mobile processor.",
        "We need to verify latency and memory usage on Android.",
        "Turn on the microphone and start recording the meeting.",
        "Can you book a hotel near the main train station?",
        "Open the settings menu and select the language list.",
        "Our team deployed a new streaming audio pipeline yesterday.",
        "I would like a cup of coffee and a small sandwich.",
        "Thank you for joining the engineering review session.",
        "The battery level is low, please connect the charger.",
        "Download the model weights to local storage first.",
        "Check the network status before starting the backup.",
        "How many languages does this speech engine support?",
        "Save the transcript to a local JSON file automatically.",
        "Good morning everyone, let us begin the daily standup.",
        "The camera lens needs cleaning before we take photos.",
        "Take a taxi to the airport at six o'clock sharp.",
        "This offline assistant works even in airplane mode.",
        "Please speak clearly into the microphone for best accuracy.",
    ],
    "ja-JP": [
        "今日は東京の天気がとても良くて暖かいです。",
        "明日の午前十時に新しいプロジェクトの会議があります。",
        "オフライン音声認識は端末上で高速に動作します。",
        "駅の近くにあるホテルを予約していただけますか。",
        "設定画面から使用する言語を選んでください。",
        "熱いコーヒーを一つとサンドイッチをお願いします。",
        "マイクをオンにして録音を開始してください。",
        "空港までタクシーで三十分くらいかかります。",
        "このカメラは夜景をとても綺麗に撮影できます。",
        "最新のモデルをローカルに保存してテストします。",
        "おはようございます、今日の予定を確認しましょう。",
        "すみません、メニューを見せていただけますか。",
        "バッテリー残量が少ないので充電してください。",
        "音声データを十六キロヘルツに変換します。",
        "次の駅で降りて右に曲がってください。",
        "日本の四季の中で秋が一番好きです。",
        "昨日のミーティングの議事録を共有しました。",
        "飛行機モードでも完全にオフラインで動きます。",
        "システムのテストを今すぐ開始してください。",
        "ご清聴ありがとうございました、質問はありますか。",
    ],
    "zh-CN": [
        "今天北京的天气非常晴朗，适合出门散步。",
        "请在中午十二点之前把最新的测试报告发给我。",
        "离线语音识别引擎可以直接在手机本地运行。",
        "我们需要在安卓设备上测试延迟和内存占用。",
        "请打开麦克风并开始录制今天的会议内容。",
        "能帮我预订一家靠近火车站的酒店吗？",
        "打开设置菜单并选择允许识别的语言列表。",
        "昨天我们部署了一套新的流式语音识别管线。",
        "麻烦给我来一杯热咖啡和一份三明治。",
        "感谢大家参加今天下午的技术评审会议。",
        "手机电量不足，请尽快连接充电器。",
        "先把量化后的模型文件保存到本地目录。",
        "这个离线语音助手在飞行模式下也能正常工作。",
        "请对着麦克风清晰地朗读测试句子。",
        "明天早上六点准时叫一辆出租车去机场。",
        "这台相机的画质在夜间表现非常出色。",
        "系统测试已经启动，请等待最终结果。",
        "我们支持同时开启多种语言并动态切换。",
        "请问附近有没有推荐的餐厅和咖啡馆？",
        "今天的演示到这里结束，谢谢各位。",
    ],
    "de-DE": [
        "Das Wetter in Berlin ist heute sonnig und angenehm warm.",
        "Bitte senden Sie mir den aktualisierten Zeitplan vor Mittag.",
        "Die Spracherkennung läuft vollständig offline auf dem Gerät.",
        "Wir prüfen Latenz und Speicherverbrauch auf Android.",
        "Schalten Sie das Mikrofon ein und starten Sie die Aufnahme.",
        "Können Sie ein Hotel in der Nähe des Bahnhofs buchen?",
        "Öffnen Sie das Menü und wählen Sie die gewünschten Sprachen.",
        "Ich hätte gern eine Tasse Kaffee und ein Brötchen bitte.",
        "Nehmen Sie um sechs Uhr ein Taxi zum Flughafen.",
        "Diese Kamera macht bei Nacht sehr scharfe Fotos.",
        "Guten Morgen zusammen, wir beginnen jetzt mit dem Test.",
        "Der Akku ist fast leer, bitte schließen Sie das Ladegerät an.",
        "Vielen Dank für Ihre Teilnahme an der heutigen Besprechung.",
        "Der Offline-Assistent funktioniert auch im Flugmodus.",
        "Bitte sprechen Sie deutlich in das Mikrofon.",
    ],
    "fr-FR": [
        "Le temps à Paris est ensoleillé et agréable aujourd'hui.",
        "Veuillez m'envoyer le planning mis à jour avant midi.",
        "La reconnaissance vocale fonctionne entièrement hors ligne.",
        "Nous vérifions la latence et la mémoire sur Android.",
        "Allumez le microphone et commencez l'enregistrement.",
        "Pouvez-vous réserver un hôtel près de la gare centrale ?",
        "Ouvrez le menu des paramètres et choisissez les langues.",
        "Je voudrais une tasse de café et un croissant s'il vous plaît.",
        "Prenez un taxi pour l'aéroport à six heures précises.",
        "Cette caméra prend de très belles photos la nuit.",
        "Bonjour à tous, commençons le test du système maintenant.",
        "La batterie est faible, veuillez brancher le chargeur.",
        "Merci d'avoir participé à la réunion technique d'aujourd'hui.",
        "Cet assistant hors ligne marche même en mode avion.",
        "Veuillez parler clairement près du microphone.",
    ],
    "ko-KR": [
        "오늘 서울의 날씨가 매우 맑고 따뜻합니다.",
        "오프라인 음성 인식 엔진이 기기에서 직접 실행됩니다.",
        "마이크를 켜고 회의 녹음을 시작해 주세요.",
        "기차역 근처의 호텔을 예약해 주시겠어요?",
        "커피 한 잔과 샌드위치 하나 부탁드립니다.",
        "안드로이드 기기에서 지연 시간과 메모리를 측정합니다.",
        "비행기 모드에서도 완전히 오프라인으로 작동합니다.",
        "안녕하세요, 오늘의 시스템 테스트를 시작하겠습니다.",
    ],
    "es-ES": [
        "El tiempo en Madrid está soleado y agradable hoy.",
        "El reconocimiento de voz funciona totalmente sin conexión.",
        "Encienda el micrófono y comience la grabación ahora.",
        "Quisiera una taza de café y un bocadillo por favor.",
        "Tome un taxi al aeropuerto a las seis en punto.",
        "Gracias por asistir a la reunión técnica de hoy.",
        "Buenos días a todos, vamos a iniciar la prueba del sistema.",
        "Esta cámara toma fotos muy nítidas por la noche.",
    ],
    "ru-RU": [
        "Сегодня в Москве солнечная и тёплая погода.",
        "Распознавание речи работает полностью автономно на устройстве.",
        "Включите микрофон и начните запись совещания.",
        "Пожалуйста, принесите чашку кофе и бутерброд.",
        "Вызовите такси в аэропорт ровно в шесть часов.",
        "Спасибо за участие в сегодняшнем техническом обзоре.",
    ],
}

CODE_SWITCH_SAMPLES = [
    # (langs, reference, [(voice_lang, text), ...])
    (["ja-JP", "en-US"], "今日は Docker と Kubernetes を使って API をデプロイします",
     [("ja-JP", "今日は"), ("en-US", "Docker"), ("ja-JP", "と"), ("en-US", "Kubernetes"), ("ja-JP", "を使って"), ("en-US", "API"), ("ja-JP", "をデプロイします")]),
    (["ja-JP", "en-US"], "Please check the pull request それから明日のミーティングに参加してください",
     [("en-US", "Please check the pull request"), ("ja-JP", "それから明日のミーティングに参加してください")]),
    (["ja-JP", "en-US"], "Android の Gradle ビルドを release モードで実行してください",
     [("en-US", "Android"), ("ja-JP", "の"), ("en-US", "Gradle"), ("ja-JP", "ビルドを"), ("en-US", "release"), ("ja-JP", "モードで実行してください")]),
    (["ja-JP", "en-US"], "Python と PyTorch でモデルを training して ONNX に出力します",
     [("en-US", "Python"), ("ja-JP", "と"), ("en-US", "PyTorch"), ("ja-JP", "でモデルを"), ("en-US", "training"), ("ja-JP", "して"), ("en-US", "ONNX"), ("ja-JP", "に出力します")]),
    (["ja-JP", "en-US"], "サーバーの CPU と memory の usage を monitor しています",
     [("ja-JP", "サーバーの"), ("en-US", "CPU"), ("ja-JP", "と"), ("en-US", "memory"), ("ja-JP", "の"), ("en-US", "usage"), ("ja-JP", "を"), ("en-US", "monitor"), ("ja-JP", "しています")]),
    (["ja-JP", "en-US"], "新しい feature branch を GitHub に push しました",
     [("ja-JP", "新しい"), ("en-US", "feature branch"), ("ja-JP", "を"), ("en-US", "GitHub"), ("ja-JP", "に"), ("en-US", "push"), ("ja-JP", "しました")]),
    (["ja-JP", "en-US"], "Let us test the streaming latency 今日のベンチマーク結果を確認します",
     [("en-US", "Let us test the streaming latency"), ("ja-JP", "今日のベンチマーク結果を確認します")]),
    (["ja-JP", "en-US"], "この JSON config ファイルの allowlist を更新してください",
     [("ja-JP", "この"), ("en-US", "JSON config"), ("ja-JP", "ファイルの"), ("en-US", "allowlist"), ("ja-JP", "を更新してください")]),
    (["zh-CN", "en-US"], "我们今天要用 Python 和 ONNX Runtime 来部署这个模型",
     [("zh-CN", "我们今天要用"), ("en-US", "Python"), ("zh-CN", "和"), ("en-US", "ONNX Runtime"), ("zh-CN", "来部署这个模型")]),
    (["zh-CN", "en-US"], "请帮我把 Android 的 Gradle 配置更新到最新版本",
     [("zh-CN", "请帮我把"), ("en-US", "Android"), ("zh-CN", "的"), ("en-US", "Gradle"), ("zh-CN", "配置更新到最新版本")]),
    (["zh-CN", "en-US"], "这个 streaming API 的 latency 非常低，完全可以跑在 mobile 上",
     [("zh-CN", "这个"), ("en-US", "streaming API"), ("zh-CN", "的"), ("en-US", "latency"), ("zh-CN", "非常低，完全可以跑在"), ("en-US", "mobile"), ("zh-CN", "上")]),
    (["zh-CN", "en-US"], "Please check the pull request 然后把测试结果同步到 Slack",
     [("en-US", "Please check the pull request"), ("zh-CN", "然后把测试结果同步到"), ("en-US", "Slack")]),
    (["zh-CN", "en-US"], "我们需要用 Docker 和 Kubernetes 来管理后台的 microservice",
     [("zh-CN", "我们需要用"), ("en-US", "Docker"), ("zh-CN", "和"), ("en-US", "Kubernetes"), ("zh-CN", "来管理后台的"), ("en-US", "microservice")]),
    (["zh-CN", "en-US"], "请在 GitHub 上提交一个新的 issue 并附上 benchmark log",
     [("zh-CN", "请在"), ("en-US", "GitHub"), ("zh-CN", "上提交一个新的"), ("en-US", "issue"), ("zh-CN", "并附上"), ("en-US", "benchmark log")]),
    (["zh-CN", "en-US"], "打开 terminal 运行 CMake 编译生成 ARM64 的 library",
     [("zh-CN", "打开"), ("en-US", "terminal"), ("zh-CN", "运行"), ("en-US", "CMake"), ("zh-CN", "编译生成"), ("en-US", "ARM64"), ("zh-CN", "的"), ("en-US", "library")]),
    (["zh-CN", "en-US"], "模型的 quantized INT8 权重在 CPU 上运行非常流畅",
     [("zh-CN", "模型的"), ("en-US", "quantized INT8"), ("zh-CN", "权重在"), ("en-US", "CPU"), ("zh-CN", "上运行非常流畅")]),
    (["de-DE", "en-US"], "Wir nutzen Docker und Kubernetes für das neue Backend Deployment",
     [("de-DE", "Wir nutzen"), ("en-US", "Docker"), ("de-DE", "und"), ("en-US", "Kubernetes"), ("de-DE", "für das neue"), ("en-US", "Backend Deployment")]),
    (["fr-FR", "en-US"], "Nous utilisons Python et ONNX Runtime pour ce modèle offline",
     [("fr-FR", "Nous utilisons"), ("en-US", "Python"), ("fr-FR", "et"), ("en-US", "ONNX Runtime"), ("fr-FR", "pour ce modèle"), ("en-US", "offline")]),
]


async def synth_mp3(voice: str, text: str, mp3_path: Path):
    comm = edge_tts.Communicate(text, voice)
    await comm.save(str(mp3_path))


def mp3_to_wav16k(mp3_path: Path, wav_path: Path):
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(mp3_path), "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(wav_path)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )


def concat_wavs(wavs, out_wav: Path):
    if len(wavs) == 1:
        os.replace(wavs[0], out_wav)
        return
    list_file = out_wav.with_suffix(".txt")
    with open(list_file, "w") as f:
        for w in wavs:
            f.write(f"file '{w}'\n")
    subprocess.run(
        ["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(list_file),
         "-ac", "1", "-ar", "16000", "-sample_fmt", "s16", str(out_wav)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    list_file.unlink(missing_ok=True)


def wav_duration(wav_path: Path) -> float:
    import wave
    with wave.open(str(wav_path), "rb") as w:
        return round(w.getnframes() / float(w.getframerate()), 3)


async def build_all():
    sem = asyncio.Semaphore(12)

    async def make_single_wav(uid: str, voice: str, text: str) -> Path:
        wav_path = WAV_DIR / f"{uid}.wav"
        if wav_path.exists() and wav_path.stat().st_size > 1000:
            return wav_path
        mp3_path = WAV_DIR / f"{uid}.mp3"
        async with sem:
            for attempt in range(3):
                try:
                    await synth_mp3(voice, text, mp3_path)
                    mp3_to_wav16k(mp3_path, wav_path)
                    mp3_path.unlink(missing_ok=True)
                    return wav_path
                except Exception:
                    if attempt == 2:
                        raise
                    await asyncio.sleep(1.0)
        return wav_path

    # 1. Synthesize all single-language clips (across available voices)
    single_tasks = []
    single_meta = []
    for lang, sents in SINGLE_SENTENCES.items():
        for idx, text in enumerate(sents):
            for v_idx, voice in enumerate(VOICES[lang]):
                uid = f"s_{lang.replace('-','_')}_{idx:02d}_v{v_idx}"
                single_tasks.append(make_single_wav(uid, voice, text))
                single_meta.append((uid, lang, text))

    # 2. Synthesize homophone clips (across available voices)
    homo_tasks = []
    homo_meta = []
    for cid, lang, text, pmap in HOMOPHONE_BANK:
        for v_idx, voice in enumerate(VOICES[lang]):
            uid = f"h_{cid}_v{v_idx}"
            homo_tasks.append(make_single_wav(uid, voice, text))
            homo_meta.append((uid, lang, text, pmap))

    print(f"Synthesizing {len(single_tasks)} single + {len(homo_tasks)} homophone WAVs ...", flush=True)
    await asyncio.gather(*(single_tasks + homo_tasks))

    # 3. Synthesize code-switching clips (2 voice variants each)
    cs_meta = []
    for cs_idx, (langs, ref, segs) in enumerate(CODE_SWITCH_SAMPLES):
        for v_idx in range(2):
            uid = f"cs_{cs_idx:02d}_v{v_idx}"
            out_wav = WAV_DIR / f"{uid}.wav"
            if not (out_wav.exists() and out_wav.stat().st_size > 1000):
                seg_wavs = []
                for s_i, (slang, stext) in enumerate(segs):
                    voice = VOICES[slang][v_idx % len(VOICES[slang])]
                    sw = await make_single_wav(f"{uid}_seg{s_i}", voice, stext)
                    seg_wavs.append(sw)
                concat_wavs(seg_wavs, out_wav)
                for sw in seg_wavs:
                    sw.unlink(missing_ok=True)
            cs_meta.append((uid, langs, ref))

    print(f"Synthesized {len(cs_meta)} code-switching WAVs.", flush=True)

    # Now build training pairs: (audio_filepath, duration, text, allowed_langs)
    # NOTE: Same WAV is paired with MULTIPLE different `allowed_langs` masks and
    # corresponding phonetic targets! That directly teaches prompt_kernel to
    # switch output script/phonetics based on prompt_mask!
    core5 = ["en-US", "ja-JP", "zh-CN", "de-DE", "fr-FR"]
    entries = []

    # Track 1 + Track 3 from single sentences
    for uid, lang, text in single_meta:
        wav_path = WAV_DIR / f"{uid}.wav"
        dur = wav_duration(wav_path)

        # (a) Exact single-language prompt
        entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": text, "allowed_langs": [lang], "track": "single"})
        # (b) Auto prompt
        entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": text, "allowed_langs": ["auto"], "track": "auto"})
        # (c) Two random multi-hot allowlist subsets containing `lang` (size 2..3)
        others = [l for l in core5 if l != lang]
        for _ in range(2):
            k = random.choice([1, 2])
            subset = sorted([lang] + random.sample(others, k))
            entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": text, "allowed_langs": subset, "track": "multihot_in"})

        # (d) Cross-lingual phonetic transliteration when `lang` is TURNED OFF!
        if lang == "ja-JP":
            rom = ja_to_romaji(text)
            zh_ph = romaji_to_zh(rom)
            if rom:
                entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": rom, "allowed_langs": ["en-US"], "track": "phonetic_ooa"})
                entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": rom, "allowed_langs": ["en-US", "fr-FR", "de-DE"], "track": "phonetic_ooa"})
            if zh_ph:
                entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": zh_ph, "allowed_langs": ["zh-CN"], "track": "phonetic_ooa"})
        elif lang == "zh-CN":
            py = zh_to_pinyin(text)
            kana = zh_to_kana(text)
            if py:
                entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": py, "allowed_langs": ["en-US"], "track": "phonetic_ooa"})
                entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": py, "allowed_langs": ["en-US", "fr-FR", "de-DE"], "track": "phonetic_ooa"})
            if kana:
                entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": kana, "allowed_langs": ["ja-JP"], "track": "phonetic_ooa"})

    # Track 3b: Curated Near-Homophones (ALL 5 language switches for EVERY clip!)
    for uid, lang, text, pmap in homo_meta:
        wav_path = WAV_DIR / f"{uid}.wav"
        dur = wav_duration(wav_path)
        for target_lang, target_text in pmap.items():
            # Repeat homophones 3x so the model nails cross-lingual switching
            for _ in range(3):
                entries.append({
                    "audio_filepath": str(wav_path),
                    "duration": dur,
                    "text": target_text,
                    "allowed_langs": [target_lang],
                    "track": "homophone_1hot",
                })
        # Also multi-hot combinations where spoken lang is OFF!
        if lang == "ja-JP":
            entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": pmap["en-US"], "allowed_langs": ["en-US", "zh-CN"], "track": "homophone_mhot"})
            entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": pmap["en-US"], "allowed_langs": ["en-US", "fr-FR", "de-DE"], "track": "homophone_mhot"})
        elif lang == "zh-CN":
            entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": pmap["en-US"], "allowed_langs": ["en-US", "fr-FR", "de-DE"], "track": "homophone_mhot"})
        elif lang in ("de-DE", "fr-FR"):
            entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": pmap["en-US"], "allowed_langs": ["zh-CN", "en-US", "ja-JP"], "track": "homophone_mhot"})

    # Track 2: Code-switching clips (repeated 4x under 2-hot and 3-hot allowlists!)
    for uid, langs, ref in cs_meta:
        wav_path = WAV_DIR / f"{uid}.wav"
        dur = wav_duration(wav_path)
        for _ in range(4):
            entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": ref, "allowed_langs": sorted(langs), "track": "code_switch"})
            if set(langs).issubset({"zh-CN", "en-US", "ja-JP"}):
                entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": ref, "allowed_langs": ["en-US", "ja-JP", "zh-CN"], "track": "code_switch_3hot"})
            entries.append({"audio_filepath": str(wav_path), "duration": dur, "text": ref, "allowed_langs": ["auto"], "track": "code_switch_auto"})

    random.shuffle(entries)
    n_val = max(60, int(len(entries) * 0.05))
    val_entries = entries[:n_val]
    train_entries = entries[n_val:]

    for name, data in [("train_manifest.jsonl", train_entries), ("val_manifest.jsonl", val_entries)]:
        p = OUT_ROOT / name
        with open(p, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"Wrote {len(data)} rows -> {p}")


if __name__ == "__main__":
    asyncio.run(build_all())
