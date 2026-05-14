import streamlit as st
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import requests
import io
from datetime import datetime

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

st.set_page_config(
    page_title="Bangladesh Flood-Crop Predictor",
    page_icon="🌾",
    layout="wide"
)

# ===============================================================
# BILINGUAL TRANSLATIONS
# ===============================================================
TRANSLATIONS = {
    "app_title":            {"en": "🌾 Flood-Aware Crop Yield Prediction",
                             "bn": "🌾 বন্যা-সচেতন ফসল উৎপাদন পূর্বাভাস"},
    "app_subtitle":         {"en": "Bangladesh Agricultural Planning System",
                             "bn": "বাংলাদেশ কৃষি পরিকল্পনা ব্যবস্থা"},
    "models_loaded":        {"en": "All 4 Models Loaded — Flood, Crop Yield, Economic Loss, and LSTM 7-Day Forecast",
                             "bn": "সকল ৪টি মডেল লোড হয়েছে — বন্যা, ফসল উৎপাদন, অর্থনৈতিক ক্ষতি ও LSTM ৭-দিনের পূর্বাভাস"},

    "select_district":      {"en": "Select Your District",       "bn": "আপনার জেলা নির্বাচন করুন"},
    "district":             {"en": "District",                   "bn": "জেলা"},
    "district_help":        {"en": "Used for the model AND for fetching live weather + 30-day history for the LSTM.",
                             "bn": "মডেলের জন্য এবং LSTM-এর জন্য ৩০ দিনের আবহাওয়ার তথ্য আনতে ব্যবহৃত হয়।"},
    "fetch_weather_btn":    {"en": "📡 Fetch Live Weather",       "bn": "📡 আবহাওয়ার তথ্য আনুন"},
    "fetching_msg":         {"en": "Fetching weather for {} from Open-Meteo...",
                             "bn": "{} জেলার আবহাওয়ার তথ্য আনা হচ্ছে..."},
    "fetch_success":        {"en": "Live weather loaded ({} days: 30 past + 7 forecast). Sliders pre-filled with today's values.",
                             "bn": "আবহাওয়ার তথ্য লোড হয়েছে ({} দিন: ৩০ দিন অতীত + ৭ দিন পূর্বাভাস)। স্লাইডার আজকের মান দিয়ে পূরণ হয়েছে।"},
    "fetch_fail":           {"en": "Could not fetch live weather ({}). Using manual sliders.",
                             "bn": "আবহাওয়ার তথ্য আনা যায়নি ({})। ম্যানুয়াল স্লাইডার ব্যবহার করুন।"},

    "weather_section":      {"en": "Weather Data (BMD / Open-Meteo)",
                             "bn": "আবহাওয়ার তথ্য (BMD / Open-Meteo)"},
    "prefilled_caption":    {"en": "✅ Pre-filled from live Open-Meteo data — adjust if needed.",
                             "bn": "✅ Open-Meteo থেকে স্বয়ংক্রিয়ভাবে পূরণ হয়েছে — প্রয়োজনে পরিবর্তন করুন।"},
    "rainfall":             {"en": "Rainfall (mm)",              "bn": "বৃষ্টিপাত (মিলিমিটার)"},
    "temperature":          {"en": "Temperature (°C)",           "bn": "তাপমাত্রা (°সে)"},
    "humidity":             {"en": "Humidity (%)",               "bn": "আর্দ্রতা (%)"},
    "wind_speed":           {"en": "Wind Speed (km/h)",          "bn": "বাতাসের গতি (কিমি/ঘণ্টা)"},
    "season":               {"en": "Season",                     "bn": "ঋতু"},
    "season_dry":           {"en": "Dry Season",                 "bn": "শুষ্ক ঋতু"},
    "season_monsoon":       {"en": "Monsoon",                    "bn": "বর্ষা"},
    "season_premonsoon":    {"en": "Pre-monsoon",                "bn": "প্রাক-বর্ষা"},

    "river_section":        {"en": "River & Farm Data (BWDB + BBS)",
                             "bn": "নদী ও খামারের তথ্য (BWDB + BBS)"},
    "water_level":          {"en": "Water Level (m)",            "bn": "পানির স্তর (মিটার)"},
    "river_discharge":      {"en": "River Discharge",            "bn": "নদীর প্রবাহ"},
    "flood_duration":       {"en": "Flood Duration (days)",      "bn": "বন্যার স্থায়িত্ব (দিন)"},
    "fertilizer":           {"en": "Fertilizer (kg)",            "bn": "সার (কেজি)"},
    "irrigation":           {"en": "Irrigation?",                "bn": "সেচ?"},
    "yes":                  {"en": "Yes",                        "bn": "হ্যাঁ"},
    "no":                   {"en": "No",                         "bn": "না"},
    "soil_type":            {"en": "Soil Type",                  "bn": "মাটির ধরন"},
    "soil_clay":            {"en": "Clay",                       "bn": "এঁটেল"},
    "soil_loam":            {"en": "Loam",                       "bn": "দোআঁশ"},
    "soil_sandy":           {"en": "Sandy",                      "bn": "বেলে"},
    "soil_silt":            {"en": "Silt",                       "bn": "পলি"},
    "farm_area":            {"en": "Farm Area (acres)",          "bn": "খামারের আয়তন (একর)"},

    # --- NEW: Crop selector ---
    "crop_type":            {"en": "Crop Type",                  "bn": "ফসলের ধরন"},
    "crop_boro":            {"en": "Boro Rice",                  "bn": "বোরো ধান"},
    "crop_aman":            {"en": "Aman Rice",                  "bn": "আমন ধান"},
    "crop_aus":             {"en": "Aus Rice",                   "bn": "আউশ ধান"},
    "crop_wheat":           {"en": "Wheat",                      "bn": "গম"},
    "crop_jute":            {"en": "Jute",                       "bn": "পাট"},
    "crop_potato":          {"en": "Potato",                     "bn": "আলু"},
    "crop_maize":           {"en": "Maize",                      "bn": "ভুট্টা"},
    "crop_help":            {"en": "Different crops have different flood tolerance. Boro is most flood-sensitive; Aman has flood-tolerant varieties.",
                             "bn": "বিভিন্ন ফসলের বন্যা সহনশীলতা ভিন্ন। বোরো ধান সবচেয়ে সংবেদনশীল; আমন ধানের বন্যা-সহনশীল জাত রয়েছে।"},

    "predict_btn":          {"en": "Predict with All 4 Models",  "bn": "৪টি মডেল দিয়ে পূর্বাভাস দিন"},
    "results_section":      {"en": "All 4 Model Results",        "bn": "সকল ৪টি মডেলের ফলাফল"},
    "model1_flood_risk":    {"en": "Model 1 — Flood Risk",       "bn": "মডেল ১ — বন্যার ঝুঁকি"},
    "model2_crop_yield":    {"en": "Model 2 — Crop Yield",       "bn": "মডেল ২ — ফসল উৎপাদন"},
    "model4_loss_acre":     {"en": "Model 4 — Loss / Acre",      "bn": "মডেল ৪ — ক্ষতি / একর"},
    "total_farm_loss":      {"en": "Total Farm Loss",            "bn": "মোট খামারের ক্ষতি"},
    "for_n_acres":          {"en": "For {} acres",               "bn": "{} একরের জন্য"},
    "no_loss":              {"en": "No loss",                    "bn": "কোনো ক্ষতি নেই"},
    "tons_per_acre":        {"en": "t/acre",                     "bn": "টন/একর"},

    "sev_low":              {"en": "LOW",                        "bn": "কম"},
    "sev_medium":           {"en": "MEDIUM",                     "bn": "মাঝারি"},
    "sev_high":             {"en": "HIGH",                       "bn": "উচ্চ"},

    "alert_low":            {"en": "Flood risk LOW for {}. Safe to farm!",
                             "bn": "{} জেলায় বন্যার ঝুঁকি কম। চাষাবাদ নিরাপদ!"},
    "alert_medium":         {"en": "Flood risk MEDIUM for {}. Monitor water levels!",
                             "bn": "{} জেলায় বন্যার ঝুঁকি মাঝারি। পানির স্তর পর্যবেক্ষণ করুন!"},
    "alert_high":           {"en": "Flood risk HIGH for {}! Delay planting!",
                             "bn": "{} জেলায় বন্যার ঝুঁকি উচ্চ! রোপণ স্থগিত করুন!"},

    "visual_analysis":      {"en": "Visual Analysis",            "bn": "ভিজ্যুয়াল বিশ্লেষণ"},
    "chart_yield_title":    {"en": "Crop Yield Comparison",      "bn": "ফসল উৎপাদনের তুলনা"},
    "chart_yield_ylabel":   {"en": "Yield (tons/acre)",          "bn": "উৎপাদন (টন/একর)"},
    "chart_normal":         {"en": "Normal\nYield",              "bn": "স্বাভাবিক\nউৎপাদন"},
    "chart_flood":          {"en": "Flood\nYield",               "bn": "বন্যাকালীন\nউৎপাদন"},
    "chart_forecast_title": {"en": "7-Day Flood Forecast",       "bn": "৭-দিনের বন্যা পূর্বাভাস"},
    "chart_forecast_ylabel":{"en": "Flood Risk (%)",             "bn": "বন্যার ঝুঁকি (%)"},
    "src_lstm_live":        {"en": "LSTM + live data",           "bn": "LSTM + সরাসরি ডেটা"},
    "src_lstm_estimated":   {"en": "LSTM (estimated history)",   "bn": "LSTM (অনুমিত ইতিহাস)"},
    "src_synthetic":        {"en": "synthetic",                  "bn": "সিন্থেটিক"},

    "lstm_tip":             {"en": "💡 Tip: click **Fetch Live Weather** above to feed the LSTM real 30-day history from Open-Meteo for a much more accurate forecast.",
                             "bn": "💡 পরামর্শ: উপরের **আবহাওয়ার তথ্য আনুন** বোতামে ক্লিক করে LSTM-কে ৩০ দিনের প্রকৃত আবহাওয়া দিন — পূর্বাভাস আরও নির্ভুল হবে।"},

    "complete_summary":     {"en": "Complete Summary",           "bn": "সম্পূর্ণ সারাংশ"},
    "item":                 {"en": "Item",                       "bn": "বিষয়"},
    "value":                {"en": "Value",                      "bn": "মান"},
    "predicted_yield":      {"en": "Predicted Yield",            "bn": "পূর্বাভাসকৃত উৎপাদন"},
    "normal_yield":         {"en": "Normal Yield",               "bn": "স্বাভাবিক উৎপাদন"},
    "yield_loss":           {"en": "Yield Loss",                 "bn": "উৎপাদন ক্ষতি"},
    "loss_per_acre":        {"en": "Loss Per Acre",              "bn": "প্রতি একরে ক্ষতি"},
    "total_loss":           {"en": "Total Loss",                 "bn": "মোট ক্ষতি"},
    "forecast_source":      {"en": "Forecast Source",            "bn": "পূর্বাভাসের উৎস"},
    "severity":             {"en": "Severity",                   "bn": "তীব্রতা"},
    "flood_risk":           {"en": "Flood Risk",                 "bn": "বন্যার ঝুঁকি"},
    "acres_unit":           {"en": "acres",                      "bn": "একর"},
    "crop_label":           {"en": "Crop",                       "bn": "ফসল"},

    "info_start":           {"en": "Pick a district, optionally fetch live weather, adjust sliders, then click Predict!",
                             "bn": "একটি জেলা বেছে নিন, প্রয়োজনে আবহাওয়ার তথ্য আনুন, স্লাইডার সামঞ্জস্য করুন, তারপর পূর্বাভাস দিন বোতামে ক্লিক করুন!"},
    "model_load_error":     {"en": "Model loading error: {}",    "bn": "মডেল লোডিং ত্রুটি: {}"},

    # --- NEW: SHAP explanations ---
    "shap_section":         {"en": "🔍 Why this prediction? (Explainable AI)",
                             "bn": "🔍 কেন এই পূর্বাভাস? (ব্যাখ্যাযোগ্য AI)"},
    "shap_intro":           {"en": "These are the factors driving the flood-risk prediction. Red bars increase flood risk; green bars decrease it.",
                             "bn": "বন্যার ঝুঁকি পূর্বাভাসকে প্রভাবিত করা প্রধান কারণগুলো নিচে দেখানো হলো। লাল বার ঝুঁকি বাড়ায়; সবুজ বার ঝুঁকি কমায়।"},
    "shap_chart_title":     {"en": "Top Factors Influencing Flood Risk",
                             "bn": "বন্যার ঝুঁকিতে প্রভাব ফেলা প্রধান কারণ"},
    "shap_increases":       {"en": "↑ Increases risk",           "bn": "↑ ঝুঁকি বাড়ায়"},
    "shap_decreases":       {"en": "↓ Decreases risk",           "bn": "↓ ঝুঁকি কমায়"},

    # --- NEW: Recommendations ---
    "recs_section":         {"en": "🌱 Recommended Actions",     "bn": "🌱 প্রস্তাবিত পদক্ষেপ"},
    "recs_intro_low":       {"en": "Conditions look favorable. Standard farming practices recommended:",
                             "bn": "পরিস্থিতি অনুকূল মনে হচ্ছে। সাধারণ চাষাবাদ পদ্ধতি প্রস্তাব করা হলো:"},
    "recs_intro_medium":    {"en": "Moderate risk detected. Take precautionary measures:",
                             "bn": "মাঝারি ঝুঁকি সনাক্ত হয়েছে। সতর্কতামূলক ব্যবস্থা নিন:"},
    "recs_intro_high":      {"en": "⚠️ HIGH RISK! Take immediate action:",
                             "bn": "⚠️ উচ্চ ঝুঁকি! অবিলম্বে পদক্ষেপ নিন:"},

    # --- NEW: SMS alert mock ---
    "sms_section":          {"en": "📱 SMS Alert (Send to Farmer)",
                             "bn": "📱 SMS সতর্কতা (কৃষককে পাঠান)"},
    "sms_phone":            {"en": "Farmer's Phone Number",      "bn": "কৃষকের মোবাইল নম্বর"},
    "sms_phone_help":       {"en": "Bangladesh format: 01XXXXXXXXX (11 digits)",
                             "bn": "বাংলাদেশের ফরম্যাট: ০১XXXXXXXXX (১১ অঙ্ক)"},
    "sms_send_btn":         {"en": "📤 Send SMS Alert",           "bn": "📤 SMS সতর্কতা পাঠান"},
    "sms_preview":          {"en": "SMS message preview:",       "bn": "SMS-এর পূর্বরূপ:"},
    "sms_sent":             {"en": "✅ SMS Alert Sent Successfully!",
                             "bn": "✅ SMS সতর্কতা সফলভাবে পাঠানো হয়েছে!"},
    "sms_sent_to":          {"en": "Sent to: {}",                "bn": "পাঠানো হয়েছে: {}"},
    "sms_invalid":          {"en": "Please enter a valid 11-digit Bangladesh phone number (e.g., 01712345678)",
                             "bn": "একটি বৈধ ১১-অঙ্কের বাংলাদেশের মোবাইল নম্বর দিন (যেমন: ০১৭১২৩৪৫৬৭৮)"},
    "sms_note":             {"en": "ℹ️ This is a demo. In production, this would integrate with Grameenphone/Robi SMS Gateway or Twilio.",
                             "bn": "ℹ️ এটি একটি ডেমো। বাস্তব ব্যবহারে এটি Grameenphone/Robi SMS Gateway বা Twilio-এর সাথে যুক্ত হবে।"},

    # --- NEW: PDF report ---
    "pdf_section":          {"en": "📥 Download Report",         "bn": "📥 রিপোর্ট ডাউনলোড করুন"},
    "pdf_intro":            {"en": "Save this prediction as a PDF report — useful for farmers, agriculture officers, or insurance claims.",
                             "bn": "এই পূর্বাভাসটি PDF রিপোর্ট হিসেবে সংরক্ষণ করুন — কৃষক, কৃষি কর্মকর্তা বা বীমা দাবির জন্য উপযোগী।"},
    "pdf_btn":              {"en": "📥 Generate & Download PDF Report",
                             "bn": "📥 PDF রিপোর্ট তৈরি ও ডাউনলোড করুন"},
    "pdf_filename":         {"en": "flood_report",                "bn": "flood_report"},
    "pdf_title":            {"en": "Flood-Aware Crop Yield Report",
                             "bn": "বন্যা-সচেতন ফসল উৎপাদন রিপোর্ট"},
    "pdf_subtitle":         {"en": "Bangladesh Agricultural Planning System",
                             "bn": "বাংলাদেশ কৃষি পরিকল্পনা ব্যবস্থা"},
    "pdf_generated_on":     {"en": "Generated on",                "bn": "তৈরির তারিখ"},
    "pdf_section_inputs":   {"en": "Input Parameters",            "bn": "ইনপুট প্যারামিটার"},
    "pdf_section_results":  {"en": "Prediction Results",          "bn": "পূর্বাভাসের ফলাফল"},
    "pdf_section_shap":     {"en": "Why this prediction (Explainable AI)",
                             "bn": "কেন এই পূর্বাভাস (ব্যাখ্যাযোগ্য AI)"},
    "pdf_section_forecast": {"en": "7-Day Flood Forecast",        "bn": "৭-দিনের বন্যা পূর্বাভাস"},
    "pdf_section_recs":     {"en": "Recommended Actions",         "bn": "প্রস্তাবিত পদক্ষেপ"},
    "pdf_footer":           {"en": "This report is generated by an ML-based decision support system. Consult your local Upazila Agriculture Office for critical decisions.",
                             "bn": "এই রিপোর্ট একটি ML-ভিত্তিক সিদ্ধান্ত সহায়তা ব্যবস্থা দ্বারা তৈরি। গুরুত্বপূর্ণ সিদ্ধান্তের জন্য স্থানীয় উপজেলা কৃষি অফিসে যোগাযোগ করুন।"},
    "pdf_no_bangla_font":   {"en": "Bangla font not found on system — PDF will be generated in English. The web interface remains in Bangla.",
                             "bn": "সিস্টেমে বাংলা ফন্ট পাওয়া যায়নি — PDF ইংরেজিতে তৈরি হবে। ওয়েব ইন্টারফেস বাংলাতেই থাকবে।"},
}

BANGLA_DIGITS = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
def bn_num(s):
    return str(s).translate(BANGLA_DIGITS)


# ===============================================================
# Language selector
# ===============================================================
if "lang" not in st.session_state:
    st.session_state.lang = "en"

with st.sidebar:
    lang_choice = st.radio(
        "🌐 Language / ভাষা",
        options=["en", "bn"],
        format_func=lambda x: "English" if x == "en" else "বাংলা",
        index=0 if st.session_state.lang == "en" else 1,
        key="lang_radio",
    )
    st.session_state.lang = lang_choice

LANG = st.session_state.lang

def t(key, *args):
    text = TRANSLATIONS.get(key, {}).get(LANG, key)
    if args:
        text = text.format(*args)
    return text

def fmt_num(n, decimals=0):
    s = f"{n:,.0f}" if decimals == 0 else f"{n:,.{decimals}f}"
    return bn_num(s) if LANG == "bn" else s


# ===============================================================
# Database: districts + crops
# ===============================================================
DISTRICTS = {
    "Dhaka":      {"code": 1,  "lat": 23.8103, "lon": 90.4125, "bn": "ঢাকা"},
    "Chattogram": {"code": 2,  "lat": 22.3569, "lon": 91.7832, "bn": "চট্টগ্রাম"},
    "Sylhet":     {"code": 3,  "lat": 24.8949, "lon": 91.8687, "bn": "সিলেট"},
    "Rajshahi":   {"code": 4,  "lat": 24.3745, "lon": 88.6042, "bn": "রাজশাহী"},
    "Khulna":     {"code": 5,  "lat": 22.8456, "lon": 89.5403, "bn": "খুলনা"},
    "Barishal":   {"code": 6,  "lat": 22.7010, "lon": 90.3535, "bn": "বরিশাল"},
    "Rangpur":    {"code": 7,  "lat": 25.7439, "lon": 89.2752, "bn": "রংপুর"},
    "Mymensingh": {"code": 8,  "lat": 24.7471, "lon": 90.4203, "bn": "ময়মনসিংহ"},
    "Cumilla":    {"code": 9,  "lat": 23.4607, "lon": 91.1809, "bn": "কুমিল্লা"},
    "Bogura":     {"code": 10, "lat": 24.8465, "lon": 89.3776, "bn": "বগুড়া"},
    "Jashore":    {"code": 11, "lat": 23.1700, "lon": 89.2137, "bn": "যশোর"},
    "Faridpur":   {"code": 12, "lat": 23.6070, "lon": 89.8429, "bn": "ফরিদপুর"},
    "Kushtia":    {"code": 13, "lat": 23.9013, "lon": 89.1206, "bn": "কুষ্টিয়া"},
    "Tangail":    {"code": 14, "lat": 24.2513, "lon": 89.9167, "bn": "টাঙ্গাইল"},
    "Noakhali":   {"code": 15, "lat": 22.8696, "lon": 91.0995, "bn": "নোয়াখালী"},
}

def district_display(name):
    return DISTRICTS[name]["bn"] if LANG == "bn" else name

# Crops with their encoded value used by the model.
# NOTE: These encodings should match your training dataset's LabelEncoder.
# Boro is most flood-sensitive, Aman has flood-tolerant varieties (BRRI dhan51/52).
CROPS = {
    "boro":   {"code": 0, "key": "crop_boro",   "flood_sensitivity": "high"},
    "aman":   {"code": 1, "key": "crop_aman",   "flood_sensitivity": "medium"},
    "aus":    {"code": 2, "key": "crop_aus",    "flood_sensitivity": "high"},
    "wheat":  {"code": 3, "key": "crop_wheat",  "flood_sensitivity": "high"},
    "jute":   {"code": 4, "key": "crop_jute",   "flood_sensitivity": "low"},
    "potato": {"code": 5, "key": "crop_potato", "flood_sensitivity": "high"},
    "maize":  {"code": 6, "key": "crop_maize",  "flood_sensitivity": "medium"},
}


# ===============================================================
# Model loading
# ===============================================================
@st.cache_resource
def load_models():
    try:
        flood = joblib.load('flood_model.pkl')
        crop  = joblib.load('crop_model.pkl')
        loss  = joblib.load('loss_model.pkl')
        from tensorflow.keras.models import load_model
        lstm = load_model('lstm_model.h5', compile=False)
        scaler = joblib.load('time_scaler.pkl')
        return flood, crop, loss, lstm, scaler, None
    except Exception as e:
        return None, None, None, None, None, str(e)

@st.cache_resource
def get_shap_explainer(_flood_model):
    """Build a TreeExplainer for the flood model. Cached for performance."""
    import shap
    return shap.TreeExplainer(_flood_model)

flood_model, crop_model, loss_model, lstm_model, time_scaler, error = load_models()
if error:
    st.error(t("model_load_error", error))
    st.stop()


# ===============================================================
# Open-Meteo weather fetcher
# ===============================================================
@st.cache_data(ttl=3600)
def fetch_weather(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "daily": ",".join(["temperature_2m_max", "temperature_2m_min",
                           "precipitation_sum", "relative_humidity_2m_mean",
                           "wind_speed_10m_max"]),
        "past_days": 30, "forecast_days": 7, "timezone": "Asia/Dhaka",
    }
    try:
        r = requests.get(url, params=params, timeout=10)
        r.raise_for_status()
        d = r.json()["daily"]
        df = pd.DataFrame({
            "date":       pd.to_datetime(d["time"]),
            "rainfall":   d["precipitation_sum"],
            "temp_max":   d["temperature_2m_max"],
            "temp_min":   d["temperature_2m_min"],
            "humidity":   d["relative_humidity_2m_mean"],
            "wind_speed": d["wind_speed_10m_max"],
        })
        df["temperature"] = (df["temp_max"] + df["temp_min"]) / 2
        for c in ["rainfall", "temperature", "humidity", "wind_speed"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
            df[c] = df[c].fillna(df[c].mean())
        return df, None
    except Exception as e:
        return None, str(e)


# ===============================================================
# Recommendation engine
# ===============================================================
# Bilingual feature names (used by SHAP chart + recommendations)
FEATURE_LABELS = {
    "rainfall_mm":      {"en": "Rainfall",            "bn": "বৃষ্টিপাত"},
    "temperature_c":    {"en": "Temperature",         "bn": "তাপমাত্রা"},
    "humidity_pct":     {"en": "Humidity",            "bn": "আর্দ্রতা"},
    "water_level_m":    {"en": "Water Level",         "bn": "পানির স্তর"},
    "river_discharge":  {"en": "River Discharge",     "bn": "নদীর প্রবাহ"},
    "flood_duration":   {"en": "Flood Duration",      "bn": "বন্যার স্থায়িত্ব"},
    "wind_speed_kmh":   {"en": "Wind Speed",          "bn": "বাতাসের গতি"},
    "season":           {"en": "Season",              "bn": "ঋতু"},
    "district_encoded": {"en": "District",            "bn": "জেলা"},
}
def feat_label(name):
    return FEATURE_LABELS.get(name, {}).get(LANG, name)

# Recommendation rules: tuples of (en_text, bn_text)
RECS_LOW = {
    "boro": [
        ("Plant on schedule; conditions are favorable",
         "নির্ধারিত সময়ে রোপণ করুন; পরিস্থিতি অনুকূল"),
        ("Apply standard urea fertilizer in 3 splits (basal, tillering, panicle initiation)",
         "৩ ধাপে স্ট্যান্ডার্ড ইউরিয়া সার প্রয়োগ করুন (মূল, কুশি, ছড়া গঠন পর্যায়ে)"),
        ("Maintain 5-7 cm standing water during vegetative stage",
         "বর্ধনশীল পর্যায়ে ৫-৭ সেমি পানি জমিতে রাখুন"),
    ],
    "aman": [
        ("Plant on schedule; transplant 25-30 day old seedlings",
         "নির্ধারিত সময়ে রোপণ করুন; ২৫-৩০ দিন বয়সী চারা প্রতিস্থাপন করুন"),
        ("Apply NPK as recommended by SAAO",
         "উপজেলা কৃষি কর্মকর্তার পরামর্শ অনুযায়ী NPK সার প্রয়োগ করুন"),
    ],
    "default": [
        ("Conditions are favorable. Proceed with normal farming practices.",
         "পরিস্থিতি অনুকূল। স্বাভাবিক চাষাবাদ চালিয়ে যান।"),
        ("Continue regular irrigation and pest monitoring",
         "নিয়মিত সেচ এবং কীটপতঙ্গ পর্যবেক্ষণ চালিয়ে যান"),
    ],
}

RECS_MEDIUM = {
    "boro": [
        ("Monitor BWDB river gauge readings daily",
         "BWDB-এর নদীর পানির স্তর প্রতিদিন পর্যবেক্ষণ করুন"),
        ("Prepare drainage channels to remove excess water quickly",
         "অতিরিক্ত পানি দ্রুত সরানোর জন্য নিকাশী নালা প্রস্তুত করুন"),
        ("Apply potash fertilizer to strengthen plant stems against waterlogging",
         "পানি জমে থাকার বিরুদ্ধে শক্তিশালী করতে পটাশ সার প্রয়োগ করুন"),
    ],
    "aman": [
        ("Consider switching to flood-tolerant varieties: BRRI dhan51 or dhan52",
         "বন্যা-সহনশীল জাতে পরিবর্তনের কথা বিবেচনা করুন: ব্রি ধান৫১ বা ব্রি ধান৫২"),
        ("Strengthen field bunds (ail) by 6-8 inches",
         "জমির আইল ৬-৮ ইঞ্চি উঁচু করুন"),
    ],
    "default": [
        ("Monitor weather updates from BMD (Bangladesh Meteorological Department) daily",
         "BMD (বাংলাদেশ আবহাওয়া অধিদপ্তর) থেকে প্রতিদিন আবহাওয়ার তথ্য নিন"),
        ("Prepare drainage system; clear blocked channels",
         "নিকাশী ব্যবস্থা প্রস্তুত করুন; বন্ধ নালা পরিষ্কার করুন"),
        ("Stock pesticides for post-flood pest outbreaks",
         "বন্যা-পরবর্তী কীটপতঙ্গের জন্য কীটনাশক মজুদ রাখুন"),
        ("Consider crop insurance via Sadharan Bima Corporation",
         "সাধারণ বীমা কর্পোরেশনের মাধ্যমে ফসল বীমার কথা বিবেচনা করুন"),
    ],
}

RECS_HIGH = {
    "boro": [
        ("⚠️ Harvest early if crop is in milking or ripening stage",
         "⚠️ ফসল দুধ গঠন বা পরিপক্বতা পর্যায়ে থাকলে দ্রুত কাটুন"),
        ("⚠️ Boro is highly flood-sensitive — total loss possible if submerged >3 days",
         "⚠️ বোরো ধান বন্যায় খুব সংবেদনশীল — ৩ দিনের বেশি ডুবে থাকলে সম্পূর্ণ ক্ষতি"),
    ],
    "aman": [
        ("⚠️ Switch immediately to BRRI dhan51/52 (can survive 12-14 days submergence)",
         "⚠️ অবিলম্বে ব্রি ধান৫১/৫২-তে পরিবর্তন করুন (১২-১৪ দিন পানির নিচে টিকতে পারে)"),
        ("⚠️ Delay transplanting by 10-14 days",
         "⚠️ চারা প্রতিস্থাপন ১০-১৪ দিন পিছিয়ে দিন"),
    ],
    "wheat": [
        ("⚠️ Wheat cannot tolerate waterlogging — consider switching to a flood-tolerant crop this season",
         "⚠️ গম পানি জমে থাকা সহ্য করতে পারে না — এই মৌসুমে বন্যা-সহনশীল ফসল বিবেচনা করুন"),
    ],
    "jute": [
        ("✓ Jute is naturally flood-tolerant — minimal action needed",
         "✓ পাট প্রাকৃতিকভাবেই বন্যা-সহনশীল — সামান্য পদক্ষেপই যথেষ্ট"),
    ],
    "default": [
        ("⚠️ Delay planting by 10-14 days if not yet sown",
         "⚠️ এখনো রোপণ না করে থাকলে ১০-১৪ দিন পিছিয়ে দিন"),
        ("⚠️ Move stored grain, seeds, and fertilizers to elevated/safe location",
         "⚠️ মজুদ ধান, বীজ এবং সার উঁচু/নিরাপদ স্থানে সরান"),
        ("⚠️ Contact local Upazila Agriculture Office (UAO) for emergency advisory",
         "⚠️ জরুরি পরামর্শের জন্য স্থানীয় উপজেলা কৃষি অফিসে যোগাযোগ করুন"),
        ("⚠️ Apply for crop insurance immediately if available",
         "⚠️ সম্ভব হলে অবিলম্বে ফসল বীমার জন্য আবেদন করুন"),
        ("⚠️ Prepare livestock evacuation plan to high ground",
         "⚠️ গবাদি পশুকে উঁচু জায়গায় সরানোর পরিকল্পনা করুন"),
    ],
}

def get_recommendations(severity_key, crop_id):
    """Return list of recommendation strings in current language."""
    rec_map = {"sev_low": RECS_LOW, "sev_medium": RECS_MEDIUM, "sev_high": RECS_HIGH}[severity_key]
    crop_specific = rec_map.get(crop_id, [])
    general = rec_map.get("default", [])
    combined = crop_specific + general
    # Pick the right language string from each (en, bn) tuple
    return [pair[0] if LANG == "en" else pair[1] for pair in combined]


# ===============================================================
# PDF Report Generation
# Builds a multi-section PDF in memory. Tries to use a Bangla-capable
# font when the UI is in Bangla; falls back to English if no such font
# is installed on the user's system.
# ===============================================================
def find_bangla_font():
    """Locate a Bangla-capable TTF on the system. Returns (regular, bold|None, name) or None."""
    candidates = [
        ("Nirmala.ttf", "NirmalaB.ttf", "NirmalaUI"),
        ("vrinda.ttf",  "vrindab.ttf",  "Vrinda"),
        ("kalpurush.ttf", None, "Kalpurush"),
        ("SolaimanLipi.ttf", None, "SolaimanLipi"),
    ]
    font_dirs = [
        r"C:\Windows\Fonts",
        os.path.expanduser("~/Library/Fonts"),
        "/Library/Fonts", "/System/Library/Fonts",
        "/usr/share/fonts/truetype", "/usr/share/fonts",
        "/usr/local/share/fonts",
        os.path.expanduser("~/.fonts"),
    ]
    for reg, bold, name in candidates:
        for d in font_dirs:
            reg_path = os.path.join(d, reg)
            if os.path.isfile(reg_path):
                bold_path = os.path.join(d, bold) if bold else None
                if bold_path and not os.path.isfile(bold_path):
                    bold_path = None
                return (reg_path, bold_path, name)
    return None

def _fig_to_buf(fig):
    """Save a matplotlib figure to an in-memory PNG buffer."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=120, bbox_inches='tight')
    buf.seek(0)
    return buf

def build_pdf_report(payload):
    """
    Build a PDF report from the prediction payload (a dict with all the
    values + chart figures). Returns a BytesIO of the PDF, plus a bool
    indicating whether Bangla rendering was possible.
    """
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import cm
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_LEFT
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table,
                                     TableStyle, Image as RLImage)
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    pdf_lang = payload['lang']  # "en" or "bn"
    bangla_ok = False
    font_regular = "Helvetica"
    font_bold = "Helvetica-Bold"

    if pdf_lang == "bn":
        font_info = find_bangla_font()
        if font_info:
            reg_path, bold_path, fname = font_info
            try:
                pdfmetrics.registerFont(TTFont(fname, reg_path))
                font_regular = fname
                if bold_path:
                    pdfmetrics.registerFont(TTFont(fname + "-Bold", bold_path))
                    font_bold = fname + "-Bold"
                else:
                    font_bold = fname  # use regular for bold if no bold variant
                bangla_ok = True
            except Exception:
                bangla_ok = False
        # If no Bangla font, fall back to English content
        if not bangla_ok:
            pdf_lang = "en"

    # Local translation helper using the chosen pdf_lang.
    # Strips emoji because reportlab's default fonts (and many Bangla fonts)
    # don't have glyphs for them — they'd render as black boxes.
    import re as _re
    _emoji_pat = _re.compile(
        "[\U0001F300-\U0001F9FF"
        "\u2600-\u27BF"
        "\uFE0F]+", flags=_re.UNICODE)
    def pt(key, *args):
        text = TRANSLATIONS.get(key, {}).get(pdf_lang, key)
        if args: text = text.format(*args)
        return _emoji_pat.sub("", text).strip()

    pdf_buf = io.BytesIO()
    doc = SimpleDocTemplate(pdf_buf, pagesize=A4,
                            leftMargin=1.8*cm, rightMargin=1.8*cm,
                            topMargin=1.5*cm, bottomMargin=1.5*cm,
                            title=pt("pdf_title"),
                            author="Bangladesh Agricultural Planning System")

    # Styles
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('T', parent=styles['Title'],
                                  fontName=font_bold, fontSize=18,
                                  alignment=TA_CENTER, spaceAfter=8)
    sub_style = ParagraphStyle('S', parent=styles['Normal'],
                                fontName=font_regular, fontSize=11,
                                alignment=TA_CENTER, textColor=colors.grey,
                                spaceAfter=14)
    h2 = ParagraphStyle('H2', parent=styles['Heading2'],
                         fontName=font_bold, fontSize=13,
                         textColor=colors.HexColor('#1D9E75'),
                         spaceBefore=12, spaceAfter=6)
    body = ParagraphStyle('B', parent=styles['Normal'],
                           fontName=font_regular, fontSize=10,
                           leading=14, spaceAfter=4)
    footer = ParagraphStyle('F', parent=styles['Normal'],
                             fontName=font_regular, fontSize=8,
                             textColor=colors.grey, alignment=TA_CENTER,
                             spaceBefore=16)

    story = []
    story.append(Paragraph(pt("pdf_title"), title_style))
    story.append(Paragraph(pt("pdf_subtitle"), sub_style))

    # Header info
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    header_data = [
        [pt("pdf_generated_on") + ":", now_str],
        [pt("district") + ":", payload['district']],
        [pt("crop_label") + ":", payload['crop']],
        [pt("season") + ":", payload['season']],
    ]
    header_tbl = Table(header_data, colWidths=[5*cm, 11*cm])
    header_tbl.setStyle(TableStyle([
        ('FONTNAME', (0,0), (0,-1), font_bold),
        ('FONTNAME', (1,0), (1,-1), font_regular),
        ('FONTSIZE', (0,0), (-1,-1), 10),
        ('PADDING', (0,0), (-1,-1), 4),
        ('BOTTOMPADDING', (0,0), (-1,-1), 4),
    ]))
    story.append(header_tbl)
    story.append(Spacer(1, 0.4*cm))

    # Results section
    story.append(Paragraph(pt("pdf_section_results"), h2))
    results_data = [
        [pt("flood_risk"), f"{payload['severity']} ({payload['flood_prob']*100:.1f}%)"],
        [pt("predicted_yield"), f"{payload['pred_yield']:.2f} {pt('tons_per_acre')}"],
        [pt("normal_yield"), f"{payload['normal_yield']:.2f} {pt('tons_per_acre')}"],
        [pt("yield_loss"), f"{payload['yield_loss']:.1f}%"],
        [pt("loss_per_acre"), f"{payload['economic_loss']:,.0f} BDT"],
        [pt("total_loss"), f"{payload['total_loss']:,.0f} BDT"],
    ]
    sev_color = {'sev_low': '#1D9E75', 'sev_medium': '#EF9F27', 'sev_high': '#D85A30'}[payload['severity_key']]
    results_tbl = Table(results_data, colWidths=[7*cm, 9*cm])
    results_tbl.setStyle(TableStyle([
        ('FONTNAME', (0,0), (0,-1), font_bold),
        ('FONTNAME', (1,0), (1,-1), font_regular),
        ('FONTSIZE', (0,0), (-1,-1), 10),
        ('GRID', (0,0), (-1,-1), 0.4, colors.lightgrey),
        ('BACKGROUND', (0,0), (1,0), colors.HexColor(sev_color)),
        ('TEXTCOLOR',  (0,0), (1,0), colors.white),
        ('PADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(results_tbl)

    # SHAP chart
    if payload.get('shap_fig'):
        story.append(Paragraph(pt("pdf_section_shap"), h2))
        story.append(RLImage(_fig_to_buf(payload['shap_fig']), width=16*cm, height=8*cm))

    # Forecast chart
    if payload.get('forecast_fig'):
        story.append(Paragraph(pt("pdf_section_forecast"), h2))
        story.append(RLImage(_fig_to_buf(payload['forecast_fig']), width=14*cm, height=6.5*cm))

    # Recommendations
    story.append(Paragraph(pt("pdf_section_recs"), h2))
    # Get recs in the PDF's language (may differ from UI if Bangla font missing)
    rec_map = {"sev_low": RECS_LOW, "sev_medium": RECS_MEDIUM, "sev_high": RECS_HIGH}[payload['severity_key']]
    combined_recs = rec_map.get(payload['crop_id'], []) + rec_map.get('default', [])
    # Strip emojis (⚠️ ✓ etc.) from PDF text since core PDF fonts don't render them.
    import re as _re
    _emoji_pat = _re.compile(
        "[\U0001F300-\U0001F9FF"   # symbols, pictographs, emoticons
        "\u2600-\u27BF"             # miscellaneous symbols + dingbats (⚠ ✓ etc.)
        "\uFE0F]+",                 # variation selector
        flags=_re.UNICODE)
    for pair in combined_recs:
        text = pair[0] if pdf_lang == "en" else pair[1]
        clean = _emoji_pat.sub("", text).strip()
        story.append(Paragraph(f"• {clean}", body))

    # Footer
    story.append(Paragraph(pt("pdf_footer"), footer))

    doc.build(story)
    pdf_buf.seek(0)
    return pdf_buf, bangla_ok


# ===============================================================
# UI
# ===============================================================
st.title(t("app_title"))
st.write(f"### {t('app_subtitle')}")
st.success(t("models_loaded"))

st.subheader(t("select_district"))
c_dist, c_btn = st.columns([3, 1])
with c_dist:
    district_name = st.selectbox(
        t("district"),
        options=list(DISTRICTS.keys()),
        index=0,
        format_func=district_display,
        help=t("district_help"),
    )
with c_btn:
    st.write("")
    st.write("")
    use_live = st.button(t("fetch_weather_btn"), use_container_width=True)

district_info = DISTRICTS[district_name]

if "weather_df" not in st.session_state:
    st.session_state.weather_df = None
    st.session_state.weather_source = "manual"

if use_live:
    with st.spinner(t("fetching_msg", district_display(district_name))):
        wdf, werr = fetch_weather(district_info["lat"], district_info["lon"])
        if werr:
            st.warning(t("fetch_fail", werr))
            st.session_state.weather_df = None
            st.session_state.weather_source = "manual"
        else:
            st.session_state.weather_df = wdf
            st.session_state.weather_source = "live"
            st.success(t("fetch_success", fmt_num(len(wdf))))

wdf = st.session_state.weather_df
if wdf is not None:
    today = wdf.iloc[29]
    default_rainfall    = int(round(float(today["rainfall"])))
    default_temperature = int(round(float(today["temperature"])))
    default_humidity    = int(round(float(today["humidity"])))
    default_wind        = int(round(float(today["wind_speed"])))
else:
    default_rainfall, default_temperature, default_humidity, default_wind = 200, 30, 75, 15

st.divider()
col1, col2 = st.columns(2)

with col1:
    st.subheader(t("weather_section"))
    if st.session_state.weather_source == "live":
        st.caption(t("prefilled_caption"))
    rainfall    = st.slider(t("rainfall"),    0, 600, min(max(default_rainfall, 0), 600))
    temperature = st.slider(t("temperature"), 15, 45, min(max(default_temperature, 15), 45))
    humidity    = st.slider(t("humidity"),    50, 100, min(max(default_humidity, 50), 100))
    wind_speed  = st.slider(t("wind_speed"),  0, 40, min(max(default_wind, 0), 40))

    season_labels = {1: t("season_dry"), 2: t("season_monsoon"), 3: t("season_premonsoon")}
    season = st.selectbox(t("season"), options=[1, 2, 3], format_func=lambda x: season_labels[x])

with col2:
    st.subheader(t("river_section"))
    water_level     = st.slider(t("water_level"), 0, 25, 8)
    river_discharge = st.slider(t("river_discharge"), 200, 9000, 3000)
    flood_duration  = st.slider(t("flood_duration"), 0, 60, 5)
    fertilizer      = st.slider(t("fertilizer"), 20, 200, 80)

    irr_labels = {0: t("no"), 1: t("yes")}
    irrigation = st.selectbox(t("irrigation"), options=[0, 1], format_func=lambda x: irr_labels[x])

    soil_labels = {1: t("soil_clay"), 2: t("soil_loam"), 3: t("soil_sandy"), 4: t("soil_silt")}
    soil_type = st.selectbox(t("soil_type"), options=[1, 2, 3, 4], format_func=lambda x: soil_labels[x])

    # NEW: Crop selector
    crop_labels = {cid: t(c["key"]) for cid, c in CROPS.items()}
    crop_id = st.selectbox(t("crop_type"), options=list(CROPS.keys()),
                            format_func=lambda x: crop_labels[x], help=t("crop_help"))
    farm_area = st.slider(t("farm_area"), 1, 10, 2)

st.divider()

# ===============================================================
# Prediction
# ===============================================================
if st.button(t("predict_btn"), type="primary", use_container_width=True):

    district_code = district_info["code"]
    crop_code = CROPS[crop_id]["code"]

    r_n  = rainfall        / 600
    t_n  = temperature     / 45
    h_n  = humidity        / 100
    w_n  = water_level     / 25
    rd_n = river_discharge / 9000
    fd_n = flood_duration  / 60
    ws_n = wind_speed      / 40
    f_n  = fertilizer      / 200

    # --- Flood model ---
    flood_df = pd.DataFrame([[r_n, t_n, h_n, w_n, rd_n, fd_n, ws_n, season, district_code]],
        columns=['rainfall_mm','temperature_c','humidity_pct','water_level_m',
                 'river_discharge','flood_duration','wind_speed_kmh','season','district_encoded'])
    try: flood_df = flood_df[flood_model.feature_names_in_]
    except Exception: pass
    flood_prob  = float(flood_model.predict_proba(flood_df)[0][1])
    flood_label = int(flood_prob > 0.5)
    if flood_prob < 0.33:   severity_key, sev_num = "sev_low", 0
    elif flood_prob < 0.66: severity_key, sev_num = "sev_medium", 1
    else:                    severity_key, sev_num = "sev_high", 2
    severity = t(severity_key)

    # --- Crop model (now using the selected crop's code) ---
    crop_df = pd.DataFrame([[r_n, t_n, h_n, 0.6, w_n, fd_n, soil_type, f_n,
                              irrigation, 0.4, 0.5, 0.6, season, district_code, crop_code,
                              flood_label, flood_prob]],
        columns=['rainfall_mm','temperature_c','humidity_pct','sunshine_hours',
                 'water_level_m','flood_duration','soil_type','fertilizer_kg',
                 'irrigation','pesticide_kg','farm_area_acre','prev_year_yield',
                 'season','district_encoded','crop_encoded','flood_occurred','flood_risk_score'])
    try: crop_df = crop_df[crop_model.feature_names_in_]
    except Exception: pass
    pred_yield = float(crop_model.predict(crop_df)[0])

    crop_normal = crop_df.copy()
    crop_normal['flood_occurred']   = 0
    crop_normal['flood_risk_score'] = 0.05
    normal_yield = float(crop_model.predict(crop_normal)[0])
    yield_loss = max(0, (normal_yield - pred_yield) / normal_yield * 100)

    # --- Loss model ---
    loss_df = pd.DataFrame([[sev_num, fd_n, r_n, w_n, soil_type, f_n,
                              farm_area / 10, irrigation, season, district_code,
                              crop_code, flood_label]],
        columns=['flood_severity','flood_duration','rainfall_mm','water_level_m',
                 'soil_type','fertilizer_kg','farm_area_acre','irrigation',
                 'season','district_encoded','crop_encoded','flood_occurred'])
    try: loss_df = loss_df[loss_model.feature_names_in_]
    except Exception: pass
    economic_loss = float(loss_model.predict(loss_df)[0])
    total_loss    = economic_loss * farm_area

    # --- LSTM forecast ---
    if wdf is not None:
        past30 = wdf.iloc[:30].copy()
        seq = np.column_stack([
            past30["rainfall"].values    / 600.0,
            past30["temperature"].values / 45.0,
            past30["humidity"].values    / 100.0,
            np.full(30, w_n), np.full(30, rd_n),
        ]).astype("float32")
        forecast_source = "lstm_live"
    else:
        rng = np.random.default_rng(42)
        noise = rng.normal(0, 0.04, size=(30, 5))
        base = np.tile([r_n, t_n, h_n, w_n, rd_n], (30, 1))
        seq = np.clip(base + noise, 0, 1).astype("float32")
        forecast_source = "lstm_estimated"
    raw_forecast = lstm_model.predict(seq.reshape(1, 30, 5), verbose=0)[0]
    forecast_7day = [float(np.clip(v, 0, 1)) for v in raw_forecast]

    # ============== Display metrics ==============
    st.subheader(t("results_section"))
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric(t("model1_flood_risk"), severity, f"{fmt_num(flood_prob*100, 1)}%")
        st.progress(float(flood_prob))
    with m2:
        delta = t("no_loss") if yield_loss <= 0 else f"-{fmt_num(yield_loss, 1)}%"
        st.metric(t("model2_crop_yield"), f"{fmt_num(pred_yield, 2)} {t('tons_per_acre')}", delta)
    with m3:
        st.metric(t("model4_loss_acre"), f"{fmt_num(economic_loss)} BDT")
    with m4:
        st.metric(t("total_farm_loss"), f"{fmt_num(total_loss)} BDT",
                  t("for_n_acres", fmt_num(farm_area)))

    st.divider()
    if severity_key == "sev_low":
        st.success(t("alert_low", district_display(district_name)))
    elif severity_key == "sev_medium":
        st.warning(t("alert_medium", district_display(district_name)))
    else:
        st.error(t("alert_high", district_display(district_name)))

    # ============== NEW: SHAP explanations ==============
    st.divider()
    st.subheader(t("shap_section"))
    st.write(t("shap_intro"))

    try:
        explainer = get_shap_explainer(flood_model)
        sv_raw = explainer.shap_values(flood_df)
        sv_arr = np.array(sv_raw)
        # Normalise to 1D contributions for the "flood" class
        if sv_arr.ndim == 3:
            contribs = sv_arr[0, :, 1]
        elif isinstance(sv_raw, list) and len(sv_raw) == 2:
            contribs = np.array(sv_raw[1])[0]
        else:
            contribs = sv_arr[0]

        # Pair feature names with contributions, sort by absolute impact
        feats = list(flood_df.columns)
        pairs = sorted(zip(feats, contribs), key=lambda x: abs(x[1]), reverse=True)
        top = pairs[:7]  # show top 7

        fig_shap, ax_shap = plt.subplots(figsize=(8, 4))
        labels = [feat_label(f) for f, _ in top]
        values = [v for _, v in top]
        colors = ['#D85A30' if v >= 0 else '#1D9E75' for v in values]
        bars = ax_shap.barh(labels[::-1], values[::-1], color=colors[::-1])
        ax_shap.axvline(x=0, color='black', linewidth=0.5)
        ax_shap.set_xlabel("SHAP contribution to flood probability")
        ax_shap.set_title("Top Factors Influencing Flood Risk")
        for bar, val in zip(bars, values[::-1]):
            x = val
            offset = 0.005 if val >= 0 else -0.005
            ax_shap.text(x + offset, bar.get_y() + bar.get_height()/2,
                         f"{val:+.3f}", va='center',
                         ha='left' if val >= 0 else 'right', fontsize=9)
        plt.tight_layout()
        st.pyplot(fig_shap)
        st.session_state.pdf_shap_fig = fig_shap  # for PDF export

        # Color-coded legend
        st.markdown(
            f"<span style='color:#D85A30'>■</span> {t('shap_increases')}    "
            f"<span style='color:#1D9E75'>■</span> {t('shap_decreases')}",
            unsafe_allow_html=True)
    except Exception as e:
        st.warning(f"SHAP explanation unavailable: {e}")

    # ============== NEW: Recommendations ==============
    st.divider()
    st.subheader(t("recs_section"))
    intro_key = {"sev_low": "recs_intro_low",
                 "sev_medium": "recs_intro_medium",
                 "sev_high": "recs_intro_high"}[severity_key]
    if severity_key == "sev_high":
        st.error(t(intro_key))
    elif severity_key == "sev_medium":
        st.warning(t(intro_key))
    else:
        st.info(t(intro_key))

    recs = get_recommendations(severity_key, crop_id)
    for r in recs:
        st.write(f"• {r}")

    # ============== Visual Analysis (existing charts) ==============
    st.divider()
    st.subheader(t("visual_analysis"))
    ch1, ch2 = st.columns(2)

    bangla_font_ok = False
    if LANG == "bn":
        try:
            import matplotlib.font_manager as fm
            for cand in ["Nirmala UI", "Vrinda", "Shonar Bangla",
                         "Kalpurush", "SolaimanLipi", "Noto Sans Bengali"]:
                if any(cand.lower() in f.name.lower() for f in fm.fontManager.ttflist):
                    plt.rcParams['font.family'] = cand
                    bangla_font_ok = True
                    break
        except Exception:
            bangla_font_ok = False
    use_bn_chart = (LANG == "bn" and bangla_font_ok)

    with ch1:
        fig1, ax1 = plt.subplots(figsize=(5, 3))
        labels = ([t("chart_normal"), t("chart_flood")] if use_bn_chart
                  else ["Normal\nYield", "Flood\nYield"])
        bars = ax1.bar(labels, [normal_yield, pred_yield],
                       color=['#1D9E75', '#D85A30'], width=0.4)
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x()+bar.get_width()/2, h+0.05, f"{h:.2f}",
                     ha='center', fontsize=11)
        ax1.set_ylabel(t("chart_yield_ylabel") if use_bn_chart else "Yield (tons/acre)")
        ax1.set_title(t("chart_yield_title") if use_bn_chart else "Crop Yield Comparison")
        st.pyplot(fig1)

    with ch2:
        fig2, ax2 = plt.subplots(figsize=(5, 3))
        days = [f"D{i+1}" for i in range(7)]
        risks = [r * 100 for r in forecast_7day]
        colors = ['#D85A30' if r > 66 else '#EF9F27' if r > 33 else '#1D9E75' for r in risks]
        ax2.bar(days, risks, color=colors)
        ax2.axhline(y=66, color='red', linestyle='--', alpha=0.5)
        ax2.axhline(y=33, color='orange', linestyle='--', alpha=0.5)
        ax2.set_ylabel(t("chart_forecast_ylabel") if use_bn_chart else "Flood Risk (%)")
        ax2.set_ylim([0, 100])
        title_main = t("chart_forecast_title") if use_bn_chart else "7-Day Flood Forecast"
        suffix_key = {"lstm_live": "src_lstm_live",
                      "lstm_estimated": "src_lstm_estimated",
                      "synthetic": "src_synthetic"}[forecast_source]
        suffix = (t(suffix_key) if use_bn_chart else
                  {"src_lstm_live": "LSTM + live data",
                   "src_lstm_estimated": "LSTM (estimated history)",
                   "src_synthetic": "synthetic"}[suffix_key])
        ax2.set_title(f"{title_main} — {suffix}")
        st.pyplot(fig2)
        st.session_state.pdf_forecast_fig = fig2  # for PDF export

    if forecast_source == "lstm_estimated":
        st.info(t("lstm_tip"))

    # ============== Summary table ==============
    st.divider()
    st.subheader(t("complete_summary"))
    src_display = {"lstm_live": t("src_lstm_live"),
                   "lstm_estimated": t("src_lstm_estimated"),
                   "synthetic": t("src_synthetic")}[forecast_source]
    st.table(pd.DataFrame({
        t("item"): [
            t("district"), t("crop_label"), t("season"), t("rainfall"), t("water_level"),
            t("farm_area"), t("flood_risk"), t("severity"),
            t("predicted_yield"), t("normal_yield"),
            t("yield_loss"), t("loss_per_acre"), t("total_loss"),
            t("forecast_source")],
        t("value"): [
            district_display(district_name),
            t(CROPS[crop_id]["key"]),
            season_labels[season],
            f"{fmt_num(rainfall)} mm",
            f"{fmt_num(water_level)} m",
            f"{fmt_num(farm_area)} {t('acres_unit')}",
            f"{fmt_num(flood_prob*100, 1)}%",
            severity,
            f"{fmt_num(pred_yield, 2)} {t('tons_per_acre')}",
            f"{fmt_num(normal_yield, 2)} {t('tons_per_acre')}",
            f"{fmt_num(yield_loss, 1)}%",
            f"{fmt_num(economic_loss)} BDT",
            f"{fmt_num(total_loss)} BDT",
            src_display]
    }))

    # ============== NEW: SMS alert mock ==============
    st.divider()
    st.subheader(t("sms_section"))

    # Build the SMS body in the current language
    crop_display = t(CROPS[crop_id]["key"])
    dist_display = district_display(district_name)
    if LANG == "bn":
        sms_body = (
            f"🌾 কৃষি সতর্কতা ({dist_display})\n"
            f"ফসল: {crop_display}\n"
            f"বন্যার ঝুঁকি: {severity} ({fmt_num(flood_prob*100, 1)}%)\n"
            f"পূর্বাভাসকৃত উৎপাদন: {fmt_num(pred_yield, 2)} টন/একর\n"
            f"সম্ভাব্য ক্ষতি: {fmt_num(total_loss)} টাকা\n"
            f"— বাংলাদেশ কৃষি পরিকল্পনা ব্যবস্থা"
        )
    else:
        sms_body = (
            f"🌾 AGRI ALERT ({dist_display})\n"
            f"Crop: {crop_display}\n"
            f"Flood Risk: {severity} ({flood_prob*100:.1f}%)\n"
            f"Predicted Yield: {pred_yield:.2f} t/acre\n"
            f"Possible Loss: {total_loss:,.0f} BDT\n"
            f"— Bangladesh Agri Planning System"
        )

    # Store essentials in session_state so the SMS form below can use them.
    # The form is OUTSIDE the predict-button block so it survives re-renders.
    st.session_state.sms_body = sms_body
    st.session_state.sms_ready = True

    # Payload for the PDF report. Strings used inside the PDF are computed
    # with translation keys at PDF-build time (since the PDF may render in
    # English even when the UI is Bangla, if no Bangla font is installed).
    st.session_state.pdf_payload = {
        "lang": LANG,
        "district": district_display(district_name),
        "crop": crop_display,
        "crop_id": crop_id,
        "season": season_labels[season],
        "severity": severity,
        "severity_key": severity_key,
        "flood_prob": flood_prob,
        "pred_yield": pred_yield,
        "normal_yield": normal_yield,
        "yield_loss": yield_loss,
        "economic_loss": economic_loss,
        "total_loss": total_loss,
        "shap_fig": st.session_state.get('pdf_shap_fig'),
        "forecast_fig": st.session_state.get('pdf_forecast_fig'),
    }
    st.session_state.pdf_ready = True

else:
    st.info(t("info_start"))


# ===============================================================
# SMS form (lives outside the predict block so it survives reruns)
# Only shown after a prediction has been made.
# ===============================================================
if st.session_state.get("sms_ready"):
    st.divider()
    with st.container():
        st.subheader(t("sms_section"))
        st.caption(t("sms_preview"))
        st.code(st.session_state.sms_body, language=None)

        c_p, c_b = st.columns([3, 1])
        with c_p:
            phone = st.text_input(t("sms_phone"), placeholder="01712345678",
                                   help=t("sms_phone_help"), key="phone_input")
        with c_b:
            st.write("")
            st.write("")
            send_clicked = st.button(t("sms_send_btn"), use_container_width=True, key="sms_btn")

        if send_clicked:
            # Validate: 11 digits, starts with 01
            digits = ''.join(c for c in phone if c.isdigit())
            if len(digits) == 11 and digits.startswith("01"):
                st.success(t("sms_sent"))
                st.info(t("sms_sent_to", digits))
                st.caption(t("sms_note"))
            else:
                st.error(t("sms_invalid"))


# ===============================================================
# PDF download section (also outside predict block, survives reruns)
# ===============================================================
if st.session_state.get("pdf_ready"):
    st.divider()
    st.subheader(t("pdf_section"))
    st.write(t("pdf_intro"))

    payload = st.session_state.pdf_payload
    # Build the PDF on demand the first time the user requests it, then cache.
    # We rebuild if language changed so the PDF matches the current UI language.
    cache_key = f"pdf_bytes_{payload['lang']}"
    if cache_key not in st.session_state:
        try:
            pdf_buf, bangla_ok = build_pdf_report(payload)
            st.session_state[cache_key] = pdf_buf.getvalue()
            st.session_state[f"pdf_bangla_ok_{payload['lang']}"] = bangla_ok
        except Exception as e:
            st.error(f"PDF generation failed: {e}")
            st.session_state[cache_key] = None

    pdf_bytes = st.session_state.get(cache_key)
    if pdf_bytes:
        # Warn if user wanted Bangla PDF but no Bangla font was found
        if payload['lang'] == "bn" and not st.session_state.get(f"pdf_bangla_ok_{payload['lang']}"):
            st.warning(t("pdf_no_bangla_font"))

        ts = datetime.now().strftime("%Y%m%d_%H%M")
        district_slug = payload['district'].replace(" ", "_")
        fname = f"{t('pdf_filename')}_{district_slug}_{ts}.pdf"
        st.download_button(
            label=t("pdf_btn"),
            data=pdf_bytes,
            file_name=fname,
            mime="application/pdf",
            use_container_width=True,
            type="primary",
        )
