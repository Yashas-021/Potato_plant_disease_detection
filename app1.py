# app.py - Potato Disease Detection (UI-enhanced)
import streamlit as st
from streamlit.components.v1 import html
import sqlite3
import hashlib
import numpy as np
import os
import tensorflow as tf

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from datetime import datetime
from streamlit_option_menu import option_menu





# ------------------------- PAGE CONFIG ---------------------------
st.set_page_config(page_title="Potato Disease Detection", page_icon="🥔", layout="centered", initial_sidebar_state="expanded")
from chatbot import chatbot_page
from about import about_page


# ------------------------- SAFE CSS + HEADER ---------------------------
def load_css():
    # Modern dark theme + cards + buttons
    html(
        """
        <style>
            /* Global background and font */
            :root{
                --bg:#0f1720;
                --card:#0b1220;
                --muted:#9aa4b2;
                --accent:#ffb86b;
                --accent-2:#7bd389;
                --glass: rgba(255,255,255,0.03);
            }
            .stApp, .main {
                background: linear-gradient(180deg, var(--bg) 0%, #0b1220 100%);
                color: #e6eef6;
                font-family: "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            }

            /* Header */
            .header {
                display:flex;
                align-items:center;
                justify-content:space-between;
                gap:20px;
                padding:16px 12px 6px 12px;
                margin-bottom:8px;
            }
            .title-block {
                display:flex;
                align-items:center;
                gap:14px;
            }
            .logo {
                width:64px;
                height:64px;
                background: radial-gradient(circle at 30% 20%, #ffd39a 0%, #ffb86b 35%, #ff8a4c 100%);
                border-radius:14px;
                display:flex;
                align-items:center;
                justify-content:center;
                font-weight:800;
                color:#1b1b1b;
                font-size:28px;
                box-shadow: 0 6px 20px rgba(0,0,0,0.6);
            }
            .app-title { font-size:22px; margin:0; font-weight:700; }
            .app-sub { color:var(--muted); margin:0; font-size:13px; margin-top:2px; }

            /* Card */
            .card {
                background: linear-gradient(180deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
                border: 1px solid rgba(255,255,255,0.03);
                padding:20px;
                border-radius:14px;
                box-shadow: 0 8px 30px rgba(2,6,23,0.6);
            }

            /* Upload area */
            .uploader {
                border: 1px dashed rgba(255,255,255,0.06);
                padding:14px;
                border-radius:10px;
                text-align:center;
                color:var(--muted);
            }

            /* Predict card */
            .predict-card {
                background: linear-gradient(90deg, rgba(14,18,26,0.5), rgba(7,10,14,0.5));
                border-radius:12px;
                padding:14px;
                margin-top:12px;
                border:1px solid rgba(255,255,255,0.03);
            }
            .predict-label { font-size:18px; font-weight:700; margin-bottom:6px; }
            .predict-sub { color:var(--muted); font-size:13px; margin-bottom:12px; }

            /* History */
            .history-item {
                display:flex;
                gap:12px;
                align-items:center;
                background:var(--glass);
                padding:10px;
                border-radius:12px;
                border:1px solid rgba(255,255,255,0.02);
            }
            .history-thumb { width:120px; height:80px; object-fit:cover; border-radius:8px; }

            /* Buttons */
            .stButton>button {
                border-radius:10px;
                padding:8px 14px;
            }

            /* Sidebar tweaks */
            .css-1d391kg { padding-top: 6px; } /* reduce default */
            .footer { color:var(--muted); font-size:12px; margin-top:18px; text-align:center; }

            /* small screens */
            @media (max-width:600px) {
                .logo { width:48px; height:48px; font-size:22px; }
                .app-title { font-size:18px; }
            }
            .metric-card {
                padding:20px;
                border-radius:14px;
                color:white;
                text-align:center;
                box-shadow:0 4px 20px rgba(0,0,0,0.4);
                margin-bottom:12px;
                border:1px solid rgba(255,255,255,0.1);
            }
            .metric-green {
                background:linear-gradient(135deg,#4ade80,#16a34a);
            }
            .metric-blue {
                background:linear-gradient(135deg,#60a5fa,#2563eb);
            }
            .metric-orange {
                background:linear-gradient(135deg,#fb923c,#ea580c);
            }
            .metric-title {
                font-size:14px;
                opacity:0.85;
            }
            .metric-value {
                font-size:26px;
                font-weight:700;
                margin-top:4px;
            }



        
          
        </style>

        <div class="header">
            <div class="title-block">
                <div class="logo">🥔</div>
                <div>
                    <div class="app-title">Potato Disease Detection</div>
                    <div class="app-sub">Leaf & tuber disease detection • quick recommendations</div>
                </div>
            </div>
            <div style="text-align:right">
                <div style="font-size:12px;color: rgba(255,255,255,0.6)">Built for growers & students</div>
                <div style="font-size:12px;color: rgba(255,255,255,0.35)">Model: ResNet / Custom</div>
            </div>
        </div>
        """,
        height=0,
    )

# call once
load_css()

st.markdown("""
<style>
.metric-card {
    width: 100%;
    background: linear-gradient(135deg, #4ade80, #16a34a);
    padding: 18px;
    border-radius: 14px;
    text-align: center;
    color: white;
    box-shadow: 0 4px 20px rgba(0,0,0,0.4);
    margin-bottom: 16px;
    border: 1px solid rgba(255,255,255,0.15);
    display: block !important;
}

.metric-blue {
    background: linear-gradient(135deg, #60a5fa, #2563eb);
}

.metric-orange {
    background: linear-gradient(135deg, #fb923c, #ea580c);
}

.metric-title {
    font-size: 14px;
    opacity: 0.9;
}

.metric-value {
    font-size: 26px;
    margin-top: 4px;
    font-weight: 700;
}
</style>
""", unsafe_allow_html=True)





# ------------------------- DATABASE SETUP ---------------------------
def init_db():
    conn = sqlite3.connect('potato_app.db')
    c = conn.cursor()

    # USER TABLE
    c.execute('''CREATE TABLE IF NOT EXISTS users(
                    username TEXT PRIMARY KEY,
                    password TEXT
                )''')

    # HISTORY TABLE (UPDATED)
    c.execute('''CREATE TABLE IF NOT EXISTS history(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT,
                    type TEXT,
                    result TEXT,
                    image_path TEXT,
                    timestamp TEXT
                )''')

    # If DB was created earlier without image_path, ensure column exists
    try:
        c.execute("PRAGMA table_info(history)")
        cols = [r[1] for r in c.fetchall()]
        if "image_path" not in cols:
            c.execute("ALTER TABLE history ADD COLUMN image_path TEXT")
    except Exception:
        pass

    conn.commit()
    conn.close()

init_db()

# ------------------------- HELPERS ---------------------------
def make_hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def save_uploaded_image(uploaded_file, username):
    folder = "user_images"
    if not os.path.exists(folder):
        os.makedirs(folder)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # keep extension if provided
    _, ext = os.path.splitext(uploaded_file.name) if hasattr(uploaded_file, "name") else ("", ".jpg")
    ext = ext if ext else ".jpg"
    filename = f"{username}_{timestamp}{ext}"
    filepath = os.path.join(folder, filename)

    with open(filepath, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return filepath

def preprocess(img_file):
    # img_file can be a file-like object from st.file_uploader
    img = image.load_img(img_file, target_size=(224, 224))
    arr = image.img_to_array(img)
    arr = np.expand_dims(arr, axis=0)
    arr = arr / 255.0
    return arr

def preprocess_tuber(img_file):
    img = image.load_img(img_file, target_size=(300, 300))
    img_array = image.img_to_array(img)
    img_array = tf.keras.applications.efficientnet.preprocess_input(img_array)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array


def get_recommendation(label, lang="en"):
    # ----------------------- ENGLISH (Expanded) ----------------------- #
    rec_en = {
        "healthy": """
## ✅ Plant / Tuber — Healthy

**Overview**
The plant/tuber shows no visible disease symptoms. Maintain practices to keep it healthy during the season and post-harvest.

**Recommended agronomic routine**
- Maintain balanced irrigation: short, frequent irrigations early in the crop and reduce before harvest to aid curing.
- Apply **NPK 10:26:26 at 45 days** and follow soil test recommendations for basal/side-dress fertilizers.
- Practice crop rotation and avoid planting potatoes after other solanaceous crops.

**Field & storage hygiene**
- Remove plant debris and volunteer potatoes to reduce inoculum.
- Use clean, disinfected crates and tools to handle tubers.
- Cure tubers for **10–14 days** at 12–15°C before storage to heal minor wounds.

**Monitoring & prevention**
- Inspect weekly for new symptoms; pick and isolate suspicious tubers.
- Use Neem oil (2–3%) on foliage as a low-risk preventive where suitable.
- Keep good ventilation in storage; separate fresh harvests from older lots.
""",

        "early": """
## 🌿 Early Blight (Alternaria solani) — Expanded Guidance

**Symptoms & cause**
- Irregular brown spots on older leaves with concentric rings; defoliation under heavy attack.
- Favored by warm, humid conditions and high leaf wetness.

**Immediate actions**
- Remove badly infected leaves and avoid overhead irrigation to reduce leaf wetness.
- Start protective spray program as soon as lesions are detected.

**Chemical control**
- Alternate contact and systemic fungicides to prevent resistance:
  - **Mancozeb 75% WP** → *2.5 g/L* (protective)
  - **Chlorothalonil 75% WP** → *2 g/L*
  - **Azoxystrobin 250 SC** → *0.5 ml/L* (systemic; rotate with others)
- Apply sprays at first sign, then repeat at **7–10 day** intervals depending on weather.

**Cultural & long-term**
- Improve plant spacing and airflow; use mulches to reduce soil splashing.
- Use certified seed and resistant varieties where available.
- Remove crop debris after harvest to reduce pathogen carryover.
""",

        "late": """
## 🥀 Late Blight (Phytophthora infestans) — Expanded Guidance

**High-risk conditions**
- Rapid spread in cool (10–20°C), wet, and misty weather; can devastate foliage and tubers quickly.

**Early containment**
- Destroy isolated infected plants and avoid moving foliage or tubers from infected fields.
- Avoid irrigation at night; minimize periods of leaf wetness.

**Fungicide strategy**
- Use systemic + contact applications and rotate modes of action:
  - **Metalaxyl + Mancozeb (e.g., Ridomil Gold/MZ)** → *2.5 g/L* (curative/systemic)
  - **Cymoxanil + Mancozeb** → *2 g/L*
  - **Dimethomorph + Mancozeb** → *2 g/L*
- Repeat every **5–7 days** during active disease pressure and after heavy rains. Alternate groups to reduce resistance risk.

**Operational tips**
- Use weather-based forecasting (if available) to time sprays.
- At harvest, avoid bringing wet foliage into storage areas and clean equipment.
- Long-term: rotate crops, use certified seed, and select tolerant varieties.
""",

        "blackspot": """
## ⚫ Blackspot (Bruising / Mechanical Injury) — Expanded Guidance

**What it is**
- Not a pathogen: internal darkening caused by impact or pressure during harvest, handling, or transport. It reduces marketability and can predispose tubers to secondary infection.

**Pre-harvest & harvest handling**
- Harvest when soil and tubers are relatively dry to reduce damage.
- Minimize the drop height of tubers into boxes; use padded conveyors or soft-lining in crates.
- Avoid excessive piling; do not overload crates.

**Post-harvest handling & curing**
- Cure tubers **10–14 days** at **12–15°C** and moderate humidity to suberize wounds and reduce blackspot expression.
- Sort and remove bruised tubers before long-term storage.

**Storage & grading**
- Store at **12–15°C** with good airflow; keep humidity steady to avoid dehydration.
- Grade by size and damage; use damaged tubers first (short-term) or process them rather than store long-term.
""",

        "dry_rot": """
## 🟤 Dry Rot (Fusarium spp.) — Expanded Guidance

**Symptoms & cause**
- Dry, sunken lesions with brown/black mycelial growth internally; usually enters through wounds, cuts, or bruises.

**Pre-storage sanitation**
- Use only well-cured, undamaged tubers for storage or seed.
- Disinfect knives and equipment before seed cutting and handling.

**Chemical & dip treatments**
- For seed/tubers before storage:
  - **Thiophanate-methyl** → *2 g/L* (dip)
  - **Carbendazim 50% WP (Bavistin)** → *1 g/L* (dip)
- Ensure tubers are fully dry after dipping before placing into storage.

**Storage management**
- Store in cool, well-ventilated rooms; avoid high humidity pockets and piles that retain moisture.
- Regularly inspect and remove any tubers showing rot to prevent spread.

**Harvest practice**
- Avoid harvesting when tubers are wet or in very compacted soils; handle gently to reduce entry points for pathogens.
""",

        "soft_rot": """
## 🟡 Soft Rot (Bacterial; Pectobacterium / Dickeya) — Expanded Guidance

**Symptoms & spread**
- Soft, wet, foul-smelling decay often starting at wounds or infection sites. Bacteria spread rapidly in warm, wet, anaerobic conditions.

**Immediate on-discovery actions**
- Remove infected tubers immediately and isolate them from healthy stock.
- Surface-disinfect handling areas and tools.

**Sanitation & chemical measures**
- Dip or wash suspect tubers in **calcium hypochlorite / bleaching powder solution (2 g/L)**, then dry thoroughly before storage.
- Clean and disinfect crates, conveyors, and knives frequently.

**Storage conditions**
- Maintain cooler temperatures (15–20°C) with good airflow and low surface moisture.
- Avoid storing tubers that are not fully cured or have recent wounds.

**Prevention & cultural**
- Improve drainage in the field; avoid waterlogging and harvest promptly after dry periods.
- Sort and use or process tubers with minor defects quickly to avoid bacterial buildup.
"""
    }

    # ----------------------- HINDI (Expanded) ----------------------- #
    rec_hi = {
        "healthy": """
## ✅ पौधा / कंद — स्वस्थ

**सारांश**
कंद/पौधे में कोई स्पष्ट रोगलक्षण नहीं दिख रहे। निरंतर देखरेख और स्वच्छता बनाए रखें।

**कृषि दिनचर्या**
- सिंचाई नियंत्रित रखें; कटाई से पहले सिंचाई कम करें ताकि कंद अच्छी तरह सुखे और क्योर कर सकें।
- 45 दिन पर **NPK 10:26:26** लगाएँ और मिट्टी परीक्षण के अनुसार अन्य पोषक दें।
- फसल चक्र अपनाएँ; सोलनेसीअस (Solanaceous) परिवार की फसलों के बाद आलू न लगाएँ।

**फील्ड एवं भंडारण स्वच्छता**
- फसल अवशेष हटाएँ और वॉलंटर पौधों को नष्ट करें।
- क्रेट और उपकरण साफ व डिसइंफेक्टेड रखें।
- कटाई के बाद **10–14 दिन** 12–15°C पर क्योरिंग करें।

**निगरानी**
- साप्ताहिक निरीक्षण करें, संदिग्ध कंद अलग रखें।
- नीम तेल (2–3%) आवश्यकतानुसार प्रयुक्त करें।
""",

        "early": """
## 🌿 अर्ली ब्लाइट (Alternaria solani) — विस्तृत निर्देश

**लक्षण व कारण**
- पुराने पत्तों पर भूरे धब्बे, कभी-कभी केंद्र में अंगुली के आकार के छल्ले।
- गर्म और आद्र मौसम में तेज़ी से फैलता है।

**तत्काल कदम**
- संक्रमित पत्तियाँ हटाएँ और ओवरहेड सिंचाई से बचें।
- लक्षण दिखते ही सुरक्षात्मक छिड़काव शुरू करें।

**रासायनिक नियंत्रण**
- संपर्क और सिस्टमिक फ़ंगिसाइड बारी-बारी से उपयोग करें:
  - **मैनकोजेब 75% WP** → *2.5 g/L*
  - **क्लोरोथालोनिल 75% WP** → *2 g/L*
  - **एज़ोक्सिस्ट्रोबिन 250 SC** → *0.5 ml/L*
- छिड़काव 7–10 दिनों के अंतराल पर करें, मौसम के अनुसार समायोजित करें।

**कृषि उपाय**
- पौधों की दूरी रखें, मल्च प्रयोग से मृदा छिटकाव कम करें।
- प्रमाणित बीज उपयोग करें और फसल अवशेष हटाएँ।
""",

        "late": """
## 🥀 लेट ब्लाइट (Phytophthora infestans) — विस्तृत निर्देश

**जोखिम**
- ठंडा (10–20°C) और गीला मौसम रिस्क बढ़ाता है; बहुत तेज़ी से फैलता है।

**नियंत्रण के उपाय**
- संक्रमित पौधों को हटाएँ; फ़सल क्षेत्र में गीले पत्तों को न फैलने दें।
- रात में सिंचाई से बचें; पत्ती गीली रहने न दें।

**फफूंदनाशी रणनीति**
- सिस्टमिक और संपर्क दोनों प्रकार के फ़ंगिसाइड बदल-बदल कर लगाएँ:
  - **मेटालेक्सिल + मैंकोजेब** → *2.5 g/L*
  - **सिमोक्सानिल + मैंकोजेब** → *2 g/L*
- सक्रिय संक्रमण के दौरान हर **5–7 दिन** छिड़काव करें और बारिश के बाद पुनरावृत्ति करें।

**लॉन्ग-टर्म**
- मौसम-आधारित निर्णय लें, प्रमाणित बीज का उपयोग करें, फसल चक्र अपनाएँ।
""",

        "blackspot": """
## ⚫ ब्लैकस्पॉट (झटके/चोट — कटाई के बाद) — विस्तृत निर्देश

**क्या है**
- यद्यपि काला धब्बा रोग नहीं है, चोट व दबाव के कारण कंद में आंतरिक काला होना होता है।

**संभाल व कटाई**
- मिट्टी व मौसम सूखा होने पर ही कटाई करें।
- क्रेट में नरम लाइनिंग या पैडिंग रखें; गिरने की ऊँचाई कम रखें।
- ओवरलोड न करें; क्रेट भरते समय सावधानी रखें।

**पकाने (Curing) व भंडारण**
- **10–14 दिन** 12–15°C पर क्योर करें ताकि जख्म सिले और ब्लैकस्पॉट कम दिखे।
- भंडारण में अच्छी हवा और स्थिर तापमान रखें; क्षतिग्रस्त कंद अलग रखें।

**श्रेणीकरण**
- क्षतिग्रस्त कंदों को अलग करके पहले उपयोग या प्रोसेसिंग के लिए रखें।
""",

        "dry_rot": """
## 🟤 ड्राई रॉट (Fusarium spp.) — विस्तृत निर्देश

**लक्षण**
- सूखे, डूबे हुए घाव; अंदर सूखा सड़न और कभी-कभार फफूंदी का विकास।

**पूर्व-भंडारण सावधानियाँ**
- केवल अच्छे तरीके से क्यूअर किए हुए, बिना जख्म वाले कंद रखें।
- उपकरण और चाकू काटने से पहले कीटाणुरहित करें।

**डिप/उपचार**
- भंडारण/सीड टबर के पहले:
  - **थायोफेनेट-मेथिल** → *2 g/L* (डिप)
  - **कार्बेन्डाजिम 50% WP** → *1 g/L* (डिप)
- डिप के बाद कंद पूरी तरह सुखाएँ और तभी भंडारण करें।

**भंडारण और कटाई**
- ठंडा, हवादार भंडारण; उच्च नमी वाले क्षेत्रों और ढेरों से बचें।
- फसल निकालते समय गीली मिट्टी में कटाई से बचें।
""",

        "soft_rot": """
## 🟡 सॉफ्ट रॉट (बैक्टीरियल) — विस्तृत निर्देश

**लक्षण व फैलाव**
- नम, गीली और बदबूदार सड़न; आमतौर पर जख्म स्टार्ट प्वाइंट से तेज़ी से फैलती है।

**तुरंत कदम**
- संक्रमित कंद तुरंत हटा दें और स्वस्थ कंदों से अलग रखें।
- प्रभावित सतहों और उपकरणों को साफ़ और कीटाणुरहित करें।

**डिसइंफेक्शन**
- संदिग्ध कंदों को **कैल्शियम हाइपोکلोराइट / ब्लीचिंग पाउडर 2 g/L** में धोएँ, फिर अच्छी तरह सुखाएँ।
- क्रेट, कन्वेयर और चाकुओं को नियमित रूप से साफ़ रखें।

**भंडारण**
- 15–20°C पर ठंडा रखें, सतह पर नमी न होने दें।
- नमी अधिक होने वाली जगहों से बचें; वेंटिलेशन सुनिश्चित करें।
"""
    }

    # ----------------------- KANNADA (Expanded) ----------------------- #
    rec_kn = {
        "healthy": """
## ✅ ಗಡ್ಡೆ / ಸಸ್ಯ — ಆರೋಗ್ಯಕರವಾಗಿದೆ

**ಸಾರಾಂಶ**
ಗಡ್ಡೆ/ಸಸ್ಯದಲ್ಲಿ ಯಾವುದೇ ರೋಗ ಲಕ್ಷಣಗಳು ಗೋಚರಿಸುತ್ತಿಲ್ಲ. ಆರೋಗ್ಯ ಕಾಪಾಡಲು ನಿಯಮಿತ ಪರಿಶೀಲನೆ ಮತ್ತು ಸ್ವಚ್ಛತೆ ಅವಶ್ಯಕ.

**ಕೃಷಿ ಕ್ರಮ**
- ನೀರಾವರಿ ನಿಯಂತ್ರಿಸಿ; ಬರೆಯುವ ಮೊದಲು ನೀರನ್ನು ಕಡಿಮೆ ಮಾಡಿ ವಿಧಾನದ ಅನುಕೂಲಕ್ಕಾಗಿ.
- 45ನೇ ದಿನಕ್ಕೆ **NPK 10:26:26** ಹಚ್ಚಿ; ಮಣ್ಣು ಪರಿಶೀಲನೆ ಆಧರಿಸಿ ಪೋಷಕಾಂಶ ಒದಗಿಸಿ.
- ಫಸಲ್ ರೋಟೇಷನ್ ಅನುಸರಿಸಿ; ಸೊಲಾನೆಸೆಯಸ್ ಕುಟುಂಬದ ನಂತರ ಕಂದು ನೆಟ್ಟರೂ ತಪ್ಪಿಸಿ.

**ಸ್ಟೋರೇಜ್ ಮತ್ತು ಸ್ವಚ್ಛತೆ**
- ಫೆಲ್ಡ್ ಅವಶೇಷಗಳನ್ನು ತೆಗೆದುಹಾಕಿ; ಕ್ರೇಟ್‌ಗಳು ಮತ್ತು ಉಪಕರಣಗಳನ್ನು ಶುದ್ಧ ವೀ
- ಕೊಯ್ದ ನಂತರ **10–14 ದಿನ** 12–15°C ನಲ್ಲಿ ಕ್ಯೂರ್ ಮಾಡಿ.

**ಮೀನಿಟರಿಂಗ್**
- ವಾರಕ್ಕೆ ಒಂದು ಸಲ ಪರಿಶೀಲಿಸಿ; ಅನುಮಾನಾಸ್ಪದ ಗಡ್ಡೆಗಳನ್ನು ಬೇರ್ಪಡಿಸಿ.
""",

        "early": """
## 🌿 ಅर्लಿ ಬ್ಲೈಟ್ (Alternaria solani) — ವಿವರವಾದ ಮಾರ್ಗದರ್ಶನ

**ಲಕ್ಷಣ ಹಾಗೂ ಕಾರಣ**
- ಹಳೆಯ ಎಲೆಗಳ ಮೇಲೆ ಉದ್ದಕ್ಟ ಹಳದಿ ಬಿಂದುಗಳು; ಉಷ್ಣ ಮತ್ತು ಆರ್ದ್ರ ಪರಿಸರದಲ್ಲಿ ಹೆಚ್ಚು ಹರಡುತ್ತದೆ.

**ತಕ್ಷಣದ ಕ್ರಮ**
- ಸೋಂಕಿತ ಎಲೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ; ಮೇಲೆಿಂದ ನೀರು ಸಿಂಪಡಿಸುವುದನ್ನು ನಿಲ್ಲಿಸಿ.
- ಲಕ್ಷಣಗಳು ಕಂಡುಬಂದಾಗವೇ ರಕ್ಷಕ ಸ್ಪ್ರೇಗಳನ್ನು ಪ್ರಾರಂಭಿಸಿ.

**ರಾಸಾಯನಿಕ ನಿಯಂತ್ರಣ**
- ಸಂಪರ್ಕ ಮತ್ತು ವ್ಯವಸ್ಥಿತ ಫಂಗಿಸೈಡ್‌ಗಳನ್ನು ಬದಾಗಿ ಬಳಸಿರಿ:
  - **ಮ್ಯಾಂಕೋಜೆಬ್ 75% WP** → *2.5 g/L*
  - **ಕ್ಲೋரோಥಾಲೊನಿಲ್ 75% WP** → *2 g/L*
  - **ಅಜೋಕ್ಸಿಸ್ಟ್ರೋಬಿನ್ 250 SC** → *0.5 ml/L*
- 7–10 ದಿನಗಳ ಅಂತರದಲ್ಲಿ ಮರುಪ್ರಯೋಗ ಮಾಡಿ.

**ಕೃಷಿ ಕ್ರಮಗಳು**
- ರೋಗ ನಿಯಂತ್ರಣಕ್ಕೆ ಸರಿಯಾದ ಹೈಬ್ರಿಡ್/ಪ್ರಮಾಣಿತ ಬೀಜ ಬಳಸಿ; ಮಣ್ಣು ಶಿಲ್ಟೆ ಜಾಗ ಉಂಟಾಗದಂತೆ ನೋಡಿಕೊಳ್ಳಿ.
""",

        "late": """
## 🥀 ಲೇಟ್ ಬ್ಲೈಟ್ (Phytophthora infestans) — ವಿವರವಾದ ಮಾರ್ಗದರ್ಶನ

**ಜೊನಿಖಾತಾ ಪರಿಸ್ಥಿತಿ**
- 10–20°C ಮತ್ತು ತೇವಾಂಶ ಹೆಚ್ಚಿದ ಪರಿಸ್ಥಿತಿಯಲ್ಲಿ ವೇಗವಾಗಿ ಹರಡುತ್ತದೆ.

**ನಿಯಂತ್ರಣ ಕ್ರಮ**
- ಸೋಂಕಿತ ಗಿಡಗಳನ್ನು ತೆಗೆದುಹಾಕಿ; ಬೇಲಿ ಭಾಗವನ್ನು ಓಡಿಸಬೇಡಿ.
- ರಾತ್ರಿ ಸಮಯದಲ್ಲಿ ನೀರಾವರಿ ನಿಲ್ಲಿಸಿ; ಎಲೆಗಳನ್ನು ಒಣಗಿಸಲು ಸಹಾಯ ಮಾಡಿ.

**ಫಂಗಿಸೈಡ್ ತಂತ್ರ**
- ವ್ಯವಸ್ಥಿತ ಮತ್ತು ಸಂರಕ್ಷಕ ಫಂಗಿಸೈಡ್ ಬದಲಾಯಿಸಿ ಬಳಸಿ:
  - **ಮೆಟಾಲಾಕ್ಸಿಲ್ + ಮ್ಯಾಂಕೋಜೆಬ್** → *2.5 g/L*
  - **ಸೈಮಾಕ್ಸಾನಿಲ್ + ಮ್ಯಾಂಕೋಜೆಬ್** → *2 g/L*
- ಸಕ್ರಿಯ ಸೋಂಕಿನ ವೇಳೆ ಪ್ರತಿ **5–7 ದಿನಕ್ಕೆ** ಸ್ಪ್ರೇ ಮಾಡಿ.

**ದೀರ್ಘಕಾಲೀನ ಕ್ರಮ**
- ಹವಾಮಾನ ಆಧಾರಿತ ನಿರ್ಧಾರಗಳನ್ನು ತೆಗೆದುಕೊಳ್ಳಿ; ಪ್ರಮಾಣಿತ ಬೀಜ ಬಳಕೆಮಾಡಿ.
""",

        "blackspot": """
## ⚫ ಬ್ಲ್ಯಾಕ್‌ಸ್ಪಾಟ್ (ಗಡ್ಡೆ ಹೊಡೆತ/ಒತ್ತಡದಿಂದ) — ವಿವರವಾದ ಮಾರ್ಗದರ್ಶನ

**ಏನು ಇದು?**
- ಇದು ರೋಗವಲ್ಲ; ಕೊಯ್ಲು, ಸಾಗಾಟ ಅಥವಾ ಸಂಗ್ರಹಣೆ ವೇಳೆ ಗಡ್ಡೆಗೆ ಆಗುವ ಹೊಡೆತ/ಒತ್ತಡದಿಂದ ಒಳಭಾಗದಲ್ಲಿ ಕಪ್ಪು ಬಣ್ಣ ಕಾಣಬಹುದು.

**ಕೊಯ್ಲು ಮತ್ತು ಹ್ಯಾಂಡ್ಲಿಂಗ್**
- ಮಣ್ಣೂ ಗಡ್ಡೆಯೂ ಸೂಕ್ಷ್ಮವಾಗಿ ಒಣಗಿರುವಾಗ ಕೊಯ್ಲು ಮಾಡುವುದು ಸೂಕ್ತ.
- ಗಡ್ಡೆಯನ್ನು ಕ್ರೇಟ್‌ಗಳಿಗೆ ಹಾಕುವಾಗ ಜಾಸ್ತಿ ಎತ್ತರದಿಂದ ಬಿಟ್ಟುಬಿಡಬೇಡಿ.
- ಕ್ರೇಟ್‌ಗಳಲ್ಲಿ ಪ್ಯಾಡಿಂಗ್/ಸಾಫ್ಟ್ ಲೈನಿಂಗ್ ಬಳಸುವುದು ಉತ್ತಮ.

**ಕ್ಯೂರಿಂಗ್ ಮತ್ತು ಸಂಗ್ರಹಣೆ**
- ಕೊಯ್ಲಿನ ನಂತರ **10–14 ದಿನ** 12–15°C ನಲ್ಲಿ ಗಡ್ಡೆಗಳನ್ನು ಕ್ಯೂರ್ ಮಾಡಿರಿ.
- ಒತ್ತಡ/ಹೊಡೆತಕ್ಕೊಳಗಾದ ಗಡ್ಡೆಗಳನ್ನು ಬೇರೆಯಾಗಿ ಬೇರ್ಪಡಿಸಿ.
- ಸಂಗ್ರಹಣೆಯಲ್ಲಿ ಶೀತಲತೆ, ಗಾಳಿ ಪ್ರವಾಹ ಮತ್ತು ಸ್ಥಿರ ತಾಪಮಾನ ಇರಲಿ.

**ಗ್ರೇಡಿಂಗ್/ವರ್ಗೀಕರಣ**
- ಹಾನಿಗೊಳಗಾದ ಗಡ್ಡೆಯನ್ನು ಶೀಘ್ರ ಬಳಸಿರಿ ಅಥವಾ ಪ್ರೊಸೆಸಿಂಗ್‌ಗೆ ಬಿಡಿರಿ; ದೀರ್ಘಾವಧಿ ಸಂಗ್ರಹಣೆ ಮಾಡಲು ಬೇಡ.
""",

        "dry_rot": """
## 🟤 ಡ್ರೈ ರಾಟ್ (Fusarium spp.) — ವಿವರವಾದ ಮಾರ್ಗದರ್ಶನ

**ಲಕ್ಷಣಗಳು**
- ಒಳಭಾಗದಲ್ಲಿ ಒಣಗಿದ, ಕಂದು/ಕಪ್ಪು ಬಣ್ಣದ ಕುಳು; ಸಾಮಾನ್ಯವಾಗಿ ಗಡ್ಡೆಗೆ ಗಾಯ/ಕಟ್ ಇರುವ ಸ್ಥಳದಿಂದ ಪ್ರವೇಶಿಸುತ್ತದೆ.

**ಪೂರ್ವ ಸಂಗ್ರಹಣಾ ಕ್ರಮಗಳು**
- ಕತ್ತರಿಸಿದ ಗಡ್ಡೆಗಳನ್ನು ಸಂಪೂರ್ಣವಾಗಿ ಒಣಗಲು ಬಿಡಿ.
- ಕತ್ತರಿಸಲು ಬಳಸುವ ಚಾಕು/ಉಪಕರಣಗಳನ್ನು ಪ್ರತಿಸಾರಿ ಡಿಸ್ಫೆಕ್ಟ್ ಮಾಡಿ.
- ಗಾಯಗಳಿರುವ ಗಡ್ಡೆಗಳನ್ನು ದೀರ್ಘಾವಧಿಯ ಸಂಗ್ರಹಣೆಗೆ ಇಡಬೇಡಿ.

**ರಾಸಾಯನಿಕ ಚಿಕಿತ್ಸೆ**
- ಸಂಗ್ರಹಣೆಗೆ ಮುನ್ನ ಕೆಳಗಿನ ಡಿಪ್‌ ಚಿಕಿತ್ಸೆ ಮಾಡಿ:
  - **ಥಿಯೋಫನೇಟ್ ಮೆಥೈಲ್** → *2 g/L*
  - **ಕಾರ್ಬೆಂಡಾಜಿಮ್ (Bavistin)** → *1 g/L*
- ಡಿಪ್ ಮಾಡಿದ ನಂತರ ಗಡ್ಡೆಗಳನ್ನು ಸಂಪೂರ್ಣವಾಗಿ ಒಣಗಿದಲ್ಲದೆ ಸಂಗ್ರಹಿಸಬೇಡಿ.

**ಸಂಗ್ರಹಣೆ ನಿರ್ವಹಣೆ**
- ತಂಪಾದ, ಶುಷ್ಕ ಮತ್ತು ಗಾಳಿ ಪ್ರವಾಹವಿರುವ ಜಾಗದಲ್ಲಿ ಇಡಿ.
- ಡೆಕ್ಕ್/ಪೈಲ್‌ಗಳನ್ನು ತುಂಬಾ ಎತ್ತರ ಮಾಡಬೇಡಿ.
- ನಿಯಮಿತವಾಗಿ ಪರೀಕ್ಷಿಸಿ ಸೋಂಕಿತ ಗಡ್ಡೆಗಳನ್ನು ತೆಗೆದುಹಾಕಿ.

**ಕೊಯ್ದಾಗ ಜಾಗರೂಕತೆ**
- ತೇವದ ಮಣ್ಣಿನಲ್ಲಿ/ಮಳೆಯಾದ ಮೇಲೆ ಕೊಯ್ಲು ಮಾಡಬೇಡಿ.
- ತೀವ್ರ ಹೊಡೆತಗಳಿಂದ ದೂರವಿರಿ; ಯಾಂತ್ರಿಕ ಹಾನಿ ಕಡಿಮೆ ಮಾಡಿದರೆ ರೋಗದ ಪ್ರವೇಶ ಕಡಿಮೆಯಾಗುತ್ತದೆ.
""",

        "soft_rot": """
## 🟡 ಸಾಫ್ಟ್ ರಾಟ್ (ಬ್ಯಾಕ್ಟೀರಿಯಾ – Pectobacterium/Dickeya) — ವಿವರವಾದ ಮಾರ್ಗದರ್ಶನ

**ಲಕ್ಷಣಗಳು**
- ಅತ್ಯಂತ ಮೃದು, ನೀರಿನಂಥ, ದುರ್ವಾಸನೆಯಿರುವ ಕುಳು; ಸಣ್ಣ ಗಾಯ/ಕಟ್ಟಿಂಗ್ ಸ್ಥಳಗಳಿಂದಲೇ ವೇಗವಾಗಿ ಹರಡುತ್ತದೆ.

**ತಕ್ಷಣದ ಕ್ರಮಗಳು**
- ಸೋಂಕಿತ ಗಡ್ಡೆಗಳನ್ನು ತಕ್ಷಣHealthy stock ನಿಂದ ಬೇರ್ಪಡಿಸಿ.
- ಸಂಗ್ರಹಣೆ ಜಾಗ, ಕ್ರೇಟ್, conveyer ಮತ್ತು ಉಪಕರಣಗಳನ್ನು ಡಿಸ್ಫೆಕ್ಟ್ ಮಾಡಿರಿ.

**ಡಿಸ್ಫೆಕ್ಷನ್ ಕ್ರಮಗಳು**
- ಅನುಮಾನಾಸ್ಪದ ಗಡ್ಡೆಗಳನ್ನು **ಕ್ಯಾಲ್ಸಿಯಂ ಹೈಪೋ ಕ್ಲೋರೈಟ್ / ಬ್ಲೀಚಿಂಗ್ ಪೌಡರ್ (2 g/L)** ದ್ರಾವಣದಲ್ಲಿ ಸ್ವಚ್ಛಗೊಳಿಸಿ.
- ತೊಳಕಿದ ನಂತರ ಸಂಪೂರ್ಣವಾಗಿ ಒಣಗಲು ಬಿಡಿರಿ.

**ಸಂಗ್ರಹಣೆ ಪರಿಸ್ಥಿತಿ**
- ತಾಪಮಾನವನ್ನು **15–20°C** ನಲ್ಲಿ ಇರಿಸಿ.
- ತೇವಾಂಶ ಅಧಿಕವಾಗದಂತೆ ನೋಡಿಕೊಳ್ಳಿ; ಗಾಳಿ ಸರಿಯಾಗಿ ಹರಿಯುವಂತೆ ಮಾಡಿ.
- ಹೊಸದಾಗಿ ಕತ್ತರಿಸಿದ ಅಥವಾ ಗಾಯಗೊಂಡ ಗಡ್ಡೆಗಳನ್ನು ದೀರ್ಘಾವಧಿ ಸಂಗ್ರಹಣೆ ಮಾಡಲು ಬೇಡ.

**ನಿರೋಧ ಮತ್ತು ಕೃಷಿ ಕ್ರಮಗಳು**
- ಹೊಲದಲ್ಲಿ ನೀರು ನಿಂತುಕೊಳ್ಳದಂತೆ ಸೂಕ್ತ ಡ್ರೆನೇಜ್ ಇರಲಿ.
- ಪ್ಯಾಕ್ ಮಾಡುವ ಮೊದಲು ಗಡ್ಡೆಗಳನ್ನು ವರ್ಗೀಕರಿಸಿ; ಸಣ್ಣ ಗಾಯಗಳಿರುವ ಗಡ್ಡೆಗಳನ್ನು ಶೀಘ್ರ ಬಳಸಿರಿ.
- ಸಂಗ್ರಹಣಾ ಕೊಠಡಿಯನ್ನು ಸ್ವಚ್ಛ ಮತ್ತು ಒಣವಾಗಿರಿಸಿ.
"""
    }

    # ----------------------- SELECT LANGUAGE ----------------------- #
    database = {"en": rec_en, "hi": rec_hi, "kn": rec_kn}

    # Normalize label
    label = label.lower().strip()

    if lang not in database:
        lang = "en"

    return database[lang].get(label, "⚠️ Recommendation not available.")



# small utility to show formatted time
def format_ts(ts_str):
    try:
        dt = datetime.fromisoformat(ts_str)
        
    except Exception:
        try:
            dt = datetime.fromisoformat(ts_str.split(".")[0])
        except Exception:
            try:
                dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S.%f")
            except Exception:
                return ts_str
    return dt.strftime("%b %d, %Y • %I:%M %p")

# --------------------------- UI COMPONENTS ------------------------------
def register_page():
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Create Account")
    st.write("Create a free account to save your prediction history.")
    col1, col2 = st.columns([2, 1])
    with col1:
        username = st.text_input("Username", key="reg_username", placeholder="Enter username")
    with col2:
        pass
    password = st.text_input("Password", key="reg_password", type="password", placeholder="At least 4 characters")
    confirm = st.text_input("Confirm Password", key="reg_confirm", type="password", placeholder="Re-enter password")

    if st.button("Create Account", key="create_account", use_container_width=True):
        if username.strip() == "":
            st.error("Username cannot be empty")
        elif len(password) < 4:
            st.error("Password must be at least 4 characters")
        elif password != confirm:
            st.error("Passwords do not match!")
        else:
            conn = sqlite3.connect("potato_app.db")
            c = conn.cursor()
            c.execute("SELECT * FROM users WHERE username=?", (username,))
            if c.fetchone():
                st.error("Username already exists!")
            else:
                c.execute("INSERT INTO users(username, password) VALUES (?, ?)", (username, make_hash(password)))
                conn.commit()
                st.success("🎉 Account created successfully! Please login.")
                st.balloons()
            conn.close()

    st.markdown("</div>", unsafe_allow_html=True)

def login_page():
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Welcome Back")
    st.write("Sign in to access your saved predictions and settings.")

    username = st.text_input("Username", key="login_username", placeholder="Enter username")
    password = st.text_input("Password", key="login_password", type="password", placeholder="Enter password")

    if st.button("Login", key="login_btn", use_container_width=True):
        conn = sqlite3.connect("potato_app.db")
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE username=? AND password=?", (username, make_hash(password)))
        user = c.fetchone()
        conn.close()

        if user:
            st.session_state.logged_in = True
            st.session_state.username = username
            st.success("🎉 Login Successful!")
            st.rerun()

            

        else:
            st.error("Incorrect username or password")

    st.markdown("</div>", unsafe_allow_html=True)


def history_page():
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.subheader("Your Prediction History")

    try:
        conn = sqlite3.connect('potato_app.db')
        c = conn.cursor()
        c.execute("SELECT type, result, image_path, timestamp FROM history WHERE username=? ORDER BY id DESC",
                  (st.session_state.username,))
        rows = c.fetchall()
        conn.close()
    except Exception as e:
        st.error(f"Database error: {e}")
        rows = []

    if rows:
        for r in rows:
            col1, col2 = st.columns([1, 3])
            with col1:
                if r[2] and os.path.exists(r[2]):
                    st.image(r[2], width=160)
                else:
                    st.write("Image missing")

            with col2:
                st.markdown(f"**Type:** {r[0]}")
                st.markdown(f"**Result:** {r[1].title()}")
                st.markdown(f"**Time:** {format_ts(r[3])}")

            with st.expander("Recommendation"):
                lang_choice = st.selectbox("Language", ["English", "Hindi", "Kannada"], key=f"hist_lang_{r}")
                lang_map = {"English": "en", "Hindi": "hi", "Kannada": "kn"}
                st.markdown(get_recommendation(r[1], lang_map[lang_choice]))


            st.markdown("---")
    else:
        st.info("No history found.")

    st.markdown("</div>", unsafe_allow_html=True)


def home_page():
    st.markdown("## 🌈 Quick Tools")

    col_a, col_b, col_c = st.columns(3)

    with col_a:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">Saved Predictions</div>
            <div class="metric-value">{get_prediction_count(st.session_state.username)}</div>
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        st.markdown(f"""
        <div class="metric-card metric-blue">
            <div class="metric-title">Models</div>
            <div class="metric-value">Leaf + Tuber</div>
        </div>
        """, unsafe_allow_html=True)

    with col_c:
        st.markdown(f"""
        <div class="metric-card metric-orange">
            <div class="metric-title">Last Login</div>
            <div class="metric-value">{datetime.now().strftime("%b %d, %Y")}</div>
        </div>
        """, unsafe_allow_html=True)

   # tab1, tab2, tab3 = st.tabs(["🌿 Leaf Detection", "🟤 Tuber Detection", "📷 Live Camera"])
    selected = option_menu(menu_title=None, options=["Leaf Detection", "Tuber Detection", "Live Camera"], icons=["leaf", "circle-square", "camera"], default_index=0, orientation="horizontal", key="main_tabs")
    # ---------------- LEAF TAB ----------------
    if selected == "Leaf Detection":
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Leaf Detection")
        st.write("Upload a clear image of the leaf (top view preferred).")
        col1, col2 = st.columns([2,1])
        with col1:
            leaf_img = st.file_uploader("Choose Leaf Image", type=["jpg", "png", "jpeg"], key="leaf_uploader", help="Drag and drop or click to browse")
        with col2:
            st.write("Tips")
            st.write("- Ensure good lighting")
            st.write("- Avoid heavy blur")
            st.write("- Capture several leaves if possible")

        if leaf_img:
            st.image(leaf_img, width=360, caption="Uploaded image preview")
            lang_choice = st.selectbox("Select Recommendation Language", 
                               ["English", "Hindi", "Kannada"],
                               key="leaf_lang")

            if st.button("Predict Leaf Disease", key="leaf_predict", use_container_width=True):
                with st.spinner("Running prediction..."):
                    try:
                        model = load_model("potato_leaf_model.h5")
                        arr = preprocess(leaf_img)
                        pred = model.predict(arr)
                        leaf_classes = ["early", "late", "healthy"]
                        label = leaf_classes[int(np.argmax(pred))]
                        lang_map = {"English": "en", "Hindi": "hi", "Kannada": "kn"}
                        rec = get_recommendation(label, lang_map[lang_choice])

                        image_path = save_uploaded_image(leaf_img, st.session_state.username)
                        conn = sqlite3.connect('potato_app.db')
                        c = conn.cursor()
                        c.execute("INSERT INTO history(username, type, result, image_path, timestamp) VALUES (?, ?, ?, ?, ?)",
                                  (st.session_state.username, "Leaf", label, image_path, datetime.now().isoformat()))
                        conn.commit()
                        conn.close()

                        st.markdown(f"<div class='predict-card'><div class='predict-label'>Prediction: {label.title()}</div><div>{rec}</div></div>", unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")
        else:
            st.markdown('<div class="uploader">No image selected — upload a leaf image to start</div>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- TUBER TAB ----------------
    if selected == "Tuber Detection":
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Tuber Detection")
        st.write("Upload a tuber image (cross-section or surface) for storage / rot checks.")
        col1, col2 = st.columns([2,1])
        with col1:
            tuber_img = st.file_uploader("Choose Tuber Image", type=["jpg", "png", "jpeg"], key="tuber_uploader", help="Drag and drop or click to browse")
        with col2:
            st.write("Tips")
            st.write("- Photo of cut tuber helps with internal rot")
            st.write("- Avoid extreme darkness")

        if tuber_img:
            st.image(tuber_img, width=360, caption="Uploaded image preview")
            lang_choice = st.selectbox("Select Recommendation Language", 
                               ["English", "Hindi", "Kannada"],
                               key="tuber_lang")
            if st.button("Predict Tuber Disease", key="tuber_predict", use_container_width=True):
                with st.spinner("Running prediction..."):
                    try:
                        model = load_model("final_model_B3.keras")
                        arr = preprocess_tuber(tuber_img)
                        pred = model.predict(arr)
                        tuber_classes = ["blackspot", "healthy", "dry_rot", "soft_rot"]


                        label = tuber_classes[int(np.argmax(pred))]
                        lang_map = {"English": "en", "Hindi": "hi", "Kannada": "kn"}
                        rec = get_recommendation(label, lang_map[lang_choice])

                        image_path = save_uploaded_image(tuber_img, st.session_state.username)
                        conn = sqlite3.connect('potato_app.db')
                        c = conn.cursor()
                        c.execute("INSERT INTO history(username, type, result, image_path, timestamp) VALUES (?, ?, ?, ?, ?)",
                                  (st.session_state.username, "Tuber", label, image_path, datetime.now().isoformat()))
                        conn.commit()
                        conn.close()

                        st.markdown(f"<div class='predict-card'><div class='predict-label'>Prediction: {label.title()}</div><div>{rec}</div></div>", unsafe_allow_html=True)
                    except Exception as e:
                        st.error(f"Error during prediction: {e}")
        else:
            st.markdown('<div class="uploader">No image selected — upload a tuber image to start</div>', unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

    # ---------------- HISTORY TAB ----------------
# ---------------- CAMERA TAB ----------------
    if selected == "Live Camera":
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.subheader("Live Camera Capture")

        camera_img = st.camera_input("Capture Image", key="camera_capture")

        if camera_img is not None:
            st.image(camera_img, caption="Captured Image Preview", width=360)
                # LANGUAGE SELECTOR for LIVE CAMERA
            lang_choice = st.selectbox("Select Recommendation Language",
                                    ["English", "Hindi", "Kannada"],
                                    key="camera_lang")

            lang_map = {"English": "en", "Hindi": "hi", "Kannada": "kn"}

            if st.button("Predict From Camera", use_container_width=True):
                with st.spinner("Running prediction..."):
                    try:
                        model = load_model("potato_leaf_model.h5")  # default model for camera
                        arr = preprocess(camera_img)
                        pred = model.predict(arr)
                        leaf_classes = ["early", "late", "healthy"]
                        label = leaf_classes[int(np.argmax(pred))]
                        rec = get_recommendation(label, lang_map[lang_choice])

                        # Save image
                        image_path = save_uploaded_image(camera_img, st.session_state.username)

                        conn = sqlite3.connect('potato_app.db')
                        c = conn.cursor()
                        c.execute("INSERT INTO history(username, type, result, image_path, timestamp) VALUES (?, ?, ?, ?, ?)",
                                (st.session_state.username, "Camera", label, image_path, datetime.now().isoformat()))
                        conn.commit()
                        conn.close()

                        st.markdown(
                            f"<div class='predict-card'><div class='predict-label'>Prediction: {label.title()}</div>"
                            f"<div class='predict-sub'>Confidence: {np.max(pred):.2f}</div><div>{rec}</div></div>",
                            unsafe_allow_html=True
                        )

                    except Exception as e:
                        st.error("Error during camera prediction: ")

        st.markdown("</div>", unsafe_allow_html=True)

# --------------------------- MAIN LOGIC ------------------------------
# initialize session state
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""

# helper: quick count of predictions
def get_prediction_count(username):
    try:
        conn = sqlite3.connect('potato_app.db')
        c = conn.cursor()
        c.execute("SELECT COUNT(*) FROM history WHERE username=?", (username,))
        n = c.fetchone()[0]
        conn.close()
        return n
    except Exception:
        return "—"

# Sidebar
# Sidebar
st.sidebar.title("Account")
if st.session_state.logged_in:
    st.sidebar.success(f"Logged in as\n*{st.session_state.username}*")
    st.sidebar.write("")

    if st.sidebar.button("Logout"):
        st.session_state.logged_in = False
        st.session_state.username = ""
        st.rerun()

    st.sidebar.markdown("*Quick Links*")

    if st.sidebar.button("Go to Home"):
        st.session_state.page = "home"
        st.rerun()

    if st.sidebar.button("📜 View History"):
        st.session_state.page = "history"
        st.rerun()
    if st.sidebar.button("🤖 Chatbot"):
        st.session_state.page = "chatbot"
        st.rerun()
    if st.sidebar.button("ℹ️ About"):
        st.session_state.page = "about"
        st.rerun()
    
    



    # ---------------- PAGE ROUTER ----------------
    if "page" not in st.session_state:
        st.session_state.page = "home"

    if st.session_state.page == "home":
        home_page()

    elif st.session_state.page == "history":
        history_page()
    elif st.session_state.page == "chatbot":
        chatbot_page()
    elif st.session_state.page == "about":
        about_page()
    
    

else:
    with st.sidebar:
        choice = option_menu(menu_title="Menu", options=["Login", "Register"])
    st.sidebar.markdown("---")
    st.sidebar.markdown("Need an account? Register to save results.")
    if choice == "Login":
        login_page()
    else:
        register_page()
