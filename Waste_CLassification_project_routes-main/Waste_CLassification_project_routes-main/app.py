# # MUST be first Streamlit command
# from __future__ import annotations
# import streamlit as st
# st.set_page_config(page_title="♻️ Eco-Sorter", page_icon="♻️", layout="wide", initial_sidebar_state="expanded")

# """
# Waste Classification System – Professional Edition v4 (Corrected and Enhanced)
# Compatible with Python 3.10-3.12
# """
# import json
# import os
# import random
# from collections import Counter
# from pathlib import Path
# from typing import Any, Dict, List, Tuple

# import numpy as np
# import plotly.express as px
# import requests
# import tensorflow as tf
# from dotenv import load_dotenv
# from geopy.geocoders import Nominatim
# from google.generativeai import GenerativeModel, configure
# from streamlit_lottie import st_lottie
# from streamlit_sortables import sort_items
# import stats_manager
# # ─────────────────────────── Configuration & Initialisation ───────────────────────────

# APP_DIR = Path(__file__).resolve().parent
# MODEL_PATH = APP_DIR / "best_waste_model_5_08.keras"
# WASTE_INFO_FILE = APP_DIR / "waste_info.json"
# LOTTIE_PATH = APP_DIR / "logo.json"

# load_dotenv()
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
# if GOOGLE_API_KEY:
#     configure(api_key=GOOGLE_API_KEY)

# # CORRECTED: Data structure is a Dict of Lists to match your original format and prevent AttributeErrors.
# # New information is added to the end of each list.
# # Index mapping: [0:desc, 1:vid1, 2:vid2, 3:tip, 4:recycled_into, 5:energy_saved]
# DEFAULT_WASTE_INFO: Dict[str, List[Any]] = {
#     "Cardboard": [
#         "<p>Cardboard waste includes packaging boxes, cartons, and other thick paperboard materials.</p>",
#         "L4o6WfW-b-k", "PFrf5KfQbkE", 
#         "Flatten boxes before recycling.", 
#         "New Cardboard, Paper Products", 70
#     ],
#     "Food Organics": [
#         "<p>Organic waste includes food scraps, vegetable peels, and other biodegradable waste.</p>",
#         "1wI5N9AA5v4", "ZzvC6J5tntA", 
#         "Start a compost bin!", 
#         "Compost, Soil Amendment", 0
#     ],
#     "Glass": [
#         "<p>Glass waste includes bottles, jars, and broken glass containers.</p>",
#         "3xFzY9yEo30", "8QnAZtGZk30", 
#         "Glass is infinitely recyclable!", 
#         "New Bottles, Fiberglass", 30
#     ],
#     "Metal": [
#         "<p>Metal waste includes aluminum cans, tin containers, and other metal scraps.</p>",
#         "wWadJxCsCJA", "bQX9znJOEuU", 
#         "Recycle all metal cans.", 
#         "New Cans, Car Parts", 95
#     ],
#     "Miscellaneous Trash": [
#         "<p>Miscellaneous trash includes non-recyclable or contaminated items like dirty tissues, sanitary products, and mixed waste.</p>",
#         "MFzoeHlzK1w", "x6rFsxD6OcE", 
#         "Dispose of properly to avoid contamination.", 
#         "Landfill", 0
#     ],
#     "Paper": [
#         "<p>Paper waste includes newspapers, notebooks, magazines, and flyers.</p>",
#         "6H7v8K9P7aQ", "c_fH7e-6YgU", 
#         "Go digital with bills.", 
#         "New Paper, Insulation", 60
#     ],
#     "Plastic": [
#         "<p>Plastic waste includes bottles, containers, bags, and packaging materials.</p>",
#         "SgTqV-6n4O0", "oS9HyzDRbP8", 
#         "Use reusable bottles/bags.", 
#         "Fleece, Furniture", 88
#     ],
#     "Textile Trash": [
#         "<p>Textile waste includes old clothes, fabric scraps, and worn-out garments.</p>",
#         "abY4Z_2QXKo", "YdeLz_PeDOU", 
#         "Donate or repurpose.", 
#         "Rags, Insulation", 0
#     ],
#     "Vegetation": [
#         "<p>Vegetation waste includes grass clippings, branches, leaves, and yard trimmings.</p>",
#         "zK0q_UW8a7g", "vJKHdzIYF2g", 
#         "Compost garden waste when possible.", 
#         "Mulch, Compost", 0
#     ]
# }

# # ─────────────────────────── Data Loading & Caching ───────────────────────────

# def ensure_waste_info() -> Dict[str, List[Any]]:
#     if not WASTE_INFO_FILE.exists():
#         WASTE_INFO_FILE.write_text(json.dumps(DEFAULT_WASTE_INFO, indent=4))
#     return json.loads(WASTE_INFO_FILE.read_text())

# @st.cache_resource(show_spinner="Loading classification model...")
# def load_model() -> tf.keras.Model:
#     return tf.keras.models.load_model(MODEL_PATH)

# @st.cache_data(show_spinner=False)
# def load_lottie(path: Path) -> Dict:
#     return json.loads(path.read_text(encoding="utf-8"))

# # Load model and class names
# @st.cache_resource
# def load_model():
#     model = tf.keras.models.load_model("best_waste_model_5_08.keras")
#     return model

# @st.cache_resource
# def load_class_names():
#     with open("class_names_5_08.json", "r") as f:
#         return json.load(f)

# model = load_model()
# class_names = load_class_names()
# img_size = (224, 224)

# # Predict function
# def predict_image(img):
#     img = img.resize(img_size)
#     img_array = tf.keras.preprocessing.image.img_to_array(img)
#     img_array = tf.expand_dims(img_array, 0)  # Add batch dimension
#     predictions = model.predict(img_array)
#     predicted_class = class_names[np.argmax(predictions)]
#     confidence = float(np.max(predictions))
#     return predicted_class, confidence

# @st.cache_data(show_spinner=False)
# def get_decomposition_data() -> Dict[str, float]:
#     return {"Batteries": 100, "Clothes": 5, "E‑waste": 500, "Glass": 4000, "Light Bulbs": 200, "Metal": 50, "Organic": 0.1, "Paper": 0.1, "Plastic": 500}

# # NOTICE 1 respected: This is your original, unchanged function logic.
# @st.cache_data(show_spinner=False, ttl=3600)
# def get_recycling_sites(lat: float, lon: float, radius_km: int = 10) -> List[Dict[str, Any]]:
#     overpass_url = "https://overpass-api.de/api/interpreter"
#     radius_m = radius_km * 1000
#     query = f"""
#     [out:json][timeout:25];
#     (
#       nwr(around:{radius_m},{lat},{lon})["amenity"~"recycling|waste_disposal|waste_transfer_station"];
#       nwr(around:{radius_m},{lat},{lon})["recycling_type"];
#       nwr(around:{radius_m},{lat},{lon})["waste"];
#     );
#     out center tags 100;
#     """
#     try:
#         res = requests.post(overpass_url, data=query, timeout=30)
#         res.raise_for_status()
#         data = res.json()
#     except Exception: return []
#     sites, seen = [], set()
#     for el in data.get("elements", []):
#         lat_e, lon_e = el.get("lat") or el.get("center", {}).get("lat"), el.get("lon") or el.get("center", {}).get("lon")
#         if lat_e is None or lon_e is None: continue
#         tags = el.get("tags", {})
#         name = tags.get("name") or tags.get("operator") or "Recycling Site"
#         addr = ", ".join(p for p in [tags.get("addr:housenumber"), tags.get("addr:street"), tags.get("addr:city")] if p)
#         sites.append({"name": name, "lat": lat_e, "lon": lon_e, "address": addr or name})
#         key = (round(lat_e, 6), round(lon_e, 6))
#         if key not in seen:
#             sites.append({"name": name, "lat": lat_e, "lon": lon_e, "address": addr or name})
#             seen.add(key)
#     return sites[:100]

# # ─────────────────────────── UI Page Renderers ───────────────────────────

# def render_classifier_page(model: tf.keras.Model, waste_info: Dict, classes: List[str]):
#     st.title("🖼️ Waste Image Classifier")
#     st.markdown("Upload a single image for detailed tips, or toggle **'Scan Your Bin'** to classify multiple items at once.")
    
#     # ✨ NEW: Toggle for "Scan Your Bin" mode
#     is_bulk_scan = st.toggle("Scan Your Bin (Multiple Images)")
#     st.markdown("---")

#     # --- SINGLE IMAGE MODE ---
#     if not is_bulk_scan:
#         input_type = st.radio("Input method", ["Upload", "Camera"], horizontal=True, key="single_input")
#         img_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"]) if input_type == "Upload" else st.camera_input("Capture an image")

#         if not img_file:
#             st_lottie(st.session_state.lottie_logo, height=260, key="lottie_main_single")
#             st.info("Upload or capture an image to begin.")
#         else:
#             col1, col2 = st.columns([0.8, 1])
#             with col1: st.image(img_file, use_container_width=True)
#             with col2:
#                 if st.button("Classify Waste 🔍", type="primary", use_container_width=True):
#                     st.session_state.pop('bulk_scan_results', None) # Clear other mode's results
#                     label, conf = classify_waste(img_file, model, classes)
#                     st.session_state.last_classification = {"label": label, "conf": conf, "img_name": getattr(img_file, 'name', 'camera_capture.jpg')}
#                     st.session_state.user_stats["classified"] = st.session_state.user_stats.get("classified", 0) + 1
#                     stats_manager.update_global_stats(classified_increment=1)
#                     st.rerun()

#         if 'last_classification' in st.session_state and st.session_state.last_classification:
#             res = st.session_state.last_classification
#             label, conf, img_name = res["label"], res["conf"], res["img_name"]
            
#             if conf > 0.85: st.success(f"**Prediction:** {label}  (Confidence: {conf:.1%})")
#             else: st.warning(f"**Prediction:** {label}  (Confidence: {conf:.1%}) - _This is a best guess._")

#             info = waste_info.get(label, [])
#             if len(info) > 3: st.info(f"🍃 **Eco-Tip:** {info[3]}", icon="💡")
#             if len(info) > 0: st.markdown(info[0], unsafe_allow_html=True)
            
#             with st.expander("Explore More"):
#                 if len(info) > 1 and info[1]: st.video(f"https://www.youtube.com/watch?v={info[1]}")
#                 if len(info) > 2 and info[2]: st.video(f"https://www.youtube.com/watch?v={info[2]}")

#             st.subheader("Was this correct?")
#             fb_col1, fb_col2, _ = st.columns([1,1,3])
#             if fb_col1.button("✔️ Yes", use_container_width=True): st.success("Thanks for the feedback!")
#             if fb_col2.button("❌ No", use_container_width=True):
#                 stats_manager.log_misclassification(img_name, label)
#                 st.info("Thank you! This feedback will be used to improve the model.")
    
#     # --- ✨ NEW: BULK SCAN MODE ---
#     else:
#         st.info("Upload all the images from your bin at once for a complete analysis.", icon="🗑️")
#         img_files = st.file_uploader("Upload images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        
#         if not img_files:
#             st_lottie(st.session_state.lottie_logo, height=260, key="lottie_main_bulk")
#             st.info("Upload one or more images to scan your bin.")
#         else:
#             st.write(f"You've uploaded {len(img_files)} images.")
#             if st.button("Analyze Bin Contents 🔬", type="primary", use_container_width=True):
#                 st.session_state.pop('last_classification', None) # Clear other mode's results
#                 progress_bar = st.progress(0, text="Analyzing images...")
#                 results_counter = Counter()
                
#                 for i, img_file in enumerate(img_files):
#                     label, _ = classify_waste(img_file, model, classes)
#                     results_counter[label] += 1
#                     progress_bar.progress((i + 1) / len(img_files), text=f"Analyzing image {i+1}/{len(img_files)}...")
                
#                 st.session_state.bulk_scan_results = dict(results_counter)
#                 stats_manager.update_global_stats(classified_increment=len(img_files))
#                 progress_bar.empty()
#                 st.rerun()

#         if 'bulk_scan_results' in st.session_state and st.session_state.bulk_scan_results:
#             results = st.session_state.bulk_scan_results
#             st.subheader("Bin Analysis Report")
            
#             sorted_results = sorted(results.items(), key=lambda item: item[1], reverse=True)
            
#             col1, col2 = st.columns(2)
#             with col1:
#                 st.markdown("##### Summary:")
#                 for label, count in sorted_results:
#                     st.markdown(f"- **{label}:** {count} item(s)")
#             with col2:
#                 fig = px.pie(names=[k for k,v in sorted_results], values=[v for k,v in sorted_results], title='Bin Composition')
#                 st.plotly_chart(fig, use_container_width=True)

#             if st.button("Scan Again", use_container_width=True):
#                 st.session_state.pop('bulk_scan_results', None)
#                 st.rerun()

# # NOTICE 1 respected: This is your original, unchanged function logic.
# def render_sorting_game_page():
#     st.title("🎮 Waste Sorting Challenge")
#     MASTER = {"🍌": "Organic", "🍎": "Organic", "🍾": "Plastic", "🧴": "Plastic", "📰": "Paper", "📦": "Paper", "🫙": "Glass", "🍷": "Glass", "🥫": "Metal", "🔩": "Metal", "📱": "E‑waste", "💻": "E‑waste", "💡": "Light Bulbs", "🔦": "Light Bulbs", "👕": "Clothes", "👖": "Clothes", "🔋": "Batteries", "🪫": "Batteries"}
#     BIN_ORDER = ["Organic", "Plastic", "Paper", "Glass", "Metal", "E‑waste", "Light Bulbs", "Clothes", "Batteries"]
    
#     if "sg_items" not in st.session_state:
#         st.session_state.sg_items = random.sample(list(MASTER.items()), 8)
#         st.session_state.sg_bins = [{"header": "Unsorted Items", "items": [i for i, _ in st.session_state.sg_items]}] + [{"header": b, "items": []} for b in BIN_ORDER]
#         st.session_state.sg_checked = False

#     if not st.session_state.sg_checked:
#         st.markdown("Drag each item into the correct bin below. Good luck!")
#         st.session_state.sg_bins = sort_items(st.session_state.sg_bins, multi_containers=True, direction="horizontal")
#         if st.button("✅ Check Answers", use_container_width=True, type="primary"):
#             st.session_state.sg_checked = True
#             st.rerun()
#     else:
#         correct_map, score = dict(st.session_state.sg_items), 0
#         for container in st.session_state.sg_bins:
#             for itm in container["items"]:
#                 if container["header"] == correct_map.get(itm): score += 1
#         st.subheader(f"📝 Your Score: {score} / 8")
#         if score > st.session_state.user_stats.get("game_high_score", 0):
#             st.session_state.user_stats["game_high_score"] = score
#         if score == 8: st.balloons(); st.success("🏆 Perfect! Add your score to the leaderboard!")
        
#         with st.form("leaderboard_form"):
#             username = st.text_input("Enter your name for the leaderboard", max_chars=12)
#             if st.form_submit_button("Submit Score"):
#                 if username.strip():
#                     stats_manager.add_to_leaderboard(username.strip(), score)
#                     st.success(f"Score for {username} submitted!")
#                 else: st.warning("Please enter a name.")

#         if st.button("🔄 Play Again", use_container_width=True):
#             for key in ["sg_items", "sg_bins", "sg_checked", "sg_submitted"]: st.session_state.pop(key, None)
#             st.rerun()

# def render_leaderboard_page():
#     st.title("🏆 Community Leaderboard")
#     st.markdown("See the top scores from players around the world!")
#     scores = stats_manager.get_leaderboard()
#     if not scores: st.info("The leaderboard is empty. Be the first to submit a score!")
#     else:
#         for i, entry in enumerate(scores):
#             rank_icon = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"**{i+1}.**"
#             st.markdown(f"### {rank_icon} `{entry['username']}` — Score: **{entry['score']}**")

# def render_material_hub_page(waste_info: dict):
#     st.title("🔬 Material Hub & Decomposition Timeline")
#     st.markdown("Explore the lifecycle of different materials.")
    
#     decomp_data = get_decomposition_data()
#     tabs = st.tabs(["**Decomposition Chart**"] + [f"**{k}**" for k in waste_info.keys()])
    
#     with tabs[0]:
#         st.subheader("Comparative Decomposition Timeline")
#         use_log_scale = st.checkbox("Use logarithmic scale", value=True)
#         fig = px.bar(x=decomp_data.keys(), y=decomp_data.values(), log_y=use_log_scale, labels={"x": "Waste Type", "y": "Years to Decompose"}, text_auto=True)
#         st.plotly_chart(fig, use_container_width=True)

#     for i, (waste_type, info) in enumerate(waste_info.items()):
#         with tabs[i+1]:
#             st.header(waste_type)
#             st.markdown(f"#### Estimated Decomposition Time: **{decomp_data.get(waste_type, 'N/A')} years**")
#             col1, col2 = st.columns(2)
#             if len(info) > 4: col1.metric("Recycled Into", info[4])
#             if len(info) > 5 and info[5] > 0: col2.metric("Energy Saved by Recycling", f"{info[5]}%")
#             if len(info) > 3: st.info(f"💡 **Eco-Tip:** {info[3]}")

# # NOTICE 1 respected: This is your original, unchanged function logic.
# import requests
# from geopy.geocoders import Nominatim
# from geopy.extra.rate_limiter import RateLimiter

# def get_recycling_sites(lat: float, lon: float, radius_km: int = 10) -> list[dict]:
#     overpass_url = "https://overpass-api.de/api/interpreter"
#     radius_m = int(radius_km * 1000)

#     query = f"""
#     [out:json][timeout:25];
#     (
#       node["amenity"="recycling"](around:{radius_m},{lat},{lon});
#       way["amenity"="recycling"](around:{radius_m},{lat},{lon});
#       rel["amenity"="recycling"](around:{radius_m},{lat},{lon});
#     );
#     out center tags;
#     """

#     try:
#         res = requests.post(overpass_url, data=query, timeout=30)
#         res.raise_for_status()
#         data = res.json()
#     except Exception as e:
#         st.error(f"Overpass API request failed: {e}")
#         return []

#     geolocator = Nominatim(user_agent="waste_locator_reverse")
#     reverse = RateLimiter(geolocator.reverse, min_delay_seconds=1)

#     sites = []
#     for el in data.get("elements", []):
#         lat_e = el.get("lat") or el.get("center", {}).get("lat")
#         lon_e = el.get("lon") or el.get("center", {}).get("lon")
#         if lat_e is None or lon_e is None:
#             continue

#         tags = el.get("tags", {})
#         name = tags.get("name") or tags.get("operator") or "Recycling Site"

#         # If no address from tags, use reverse geocoding
#         addr_parts = [
#             tags.get("addr:housenumber"),
#             tags.get("addr:street"),
#             tags.get("addr:suburb"),
#             tags.get("addr:city"),
#             tags.get("addr:state"),
#             tags.get("addr:postcode"),
#         ]
#         address = ", ".join(part for part in addr_parts if part)

#         if not address:
#             try:
#                 location = reverse((lat_e, lon_e), exactly_one=True, language="en")
#                 address = location.address if location else "Address not available"
#             except Exception:
#                 address = "Address not available"

#         sites.append({
#             "name": name,
#             "lat": lat_e,
#             "lon": lon_e,
#             "address": address,
#             "tags": tags
#         })

#     # Remove duplicates
#     seen = set()
#     unique_sites = []
#     for s in sites:
#         key = (round(s["lat"], 6), round(s["lon"], 6))
#         if key not in seen:
#             seen.add(key)
#             unique_sites.append(s)
#     return unique_sites

# from streamlit_geolocation import streamlit_geolocation

# def render_nearby_bins_page(classes: list[str]) -> None:
#     st.title("📍 Nearby Recycling & Drop‑off Centres")
#     st.markdown("Find a disposal site near you. **Use your current location** or **search by city**.")

#     location = streamlit_geolocation()
#     use_current_loc = st.toggle(
#         "Use my current location",
#         value=bool(location and location.get("latitude"))
#     )

#     lat = lon = None
#     city = None

#     if use_current_loc and location.get("latitude"):
#         lat, lon = location["latitude"], location["longitude"]
#         st.success(f"Using your location: `{lat:.4f}, {lon:.4f}`")
#     else:
#         city = st.text_input("Enter a city or locality")
#         if st.button("🔍 Search City", use_container_width=True):
#             geoloc = Nominatim(user_agent="waste_locator_streamlit")
#             loc = geoloc.geocode(city)
#             if loc:
#                 lat, lon = loc.latitude, loc.longitude
#                 st.success(f"Found location: `{lat:.4f}, {lon:.4f}`")
#             else:
#                 st.warning("City not found. Try a nearby city or correct spelling.")

#     radius = st.slider("Search radius (km)", 2, 50, 10)
#     waste_filter = st.selectbox("Filter by waste type (optional)", ["All"] + classes, index=0)

#     if lat and lon:
#         with st.spinner(f"Searching within {radius} km..."):
#             sites = get_recycling_sites(lat, lon, radius)

#         if not sites:
#             st.info("No recycling sites found in this area.")
#             return

#         if waste_filter != "All":
#             sites = [s for s in sites if waste_filter.lower() in str(s["tags"]).lower()]

#         st.success(f"Found **{len(sites)}** recycling site(s).")

#         st.map({"lat": [s["lat"] for s in sites], "lon": [s["lon"] for s in sites]})

#         for s in sites:
#             maps_url = f"https://www.google.com/maps/search/?api=1&query={s['lat']},{s['lon']}"
#             st.markdown(
#                 f"**{s['name']}**\n"
#                 f"- 📍 {s['address']}  \n"
#                 f"[🗺️ Directions]({maps_url})",
#                 unsafe_allow_html=True
#             )


# # NOTICE 1 respected: This is your original, unchanged function logic.
# def render_qna_page():
#     st.title("🤖 Recycling Q&A with Gemini")
#     if not GOOGLE_API_KEY:
#         st.error("This feature requires a `GOOGLE_API_KEY`.")
#         return
#     if "messages" not in st.session_state:
#         st.session_state.messages = [{"role": "assistant", "content": "Hi! How can I help?"}]
#     for msg in st.session_state.messages:
#         with st.chat_message(msg["role"]): st.markdown(msg["content"])
    
#     system_prompt = "You are a helpful, expert assistant on waste management and recycling named 'Eco'. Provide clear, concise, and actionable advice. Use emojis."
#     if prompt := st.chat_input("Ask your question..."):
#         st.session_state.messages.append({"role": "user", "content": prompt})
#         with st.chat_message("user"): st.markdown(prompt)
#         with st.spinner("Eco is thinking..."):
#             try:
#                 model = GenerativeModel("gemini-1.5-flash")
#                 response = model.generate_content(system_prompt + "\n\n" + json.dumps(st.session_state.messages))
#                 st.session_state.messages.append({"role": "assistant", "content": response.text})
#                 with st.chat_message("assistant"): st.markdown(response.text)
#             except Exception as e: st.error(f"⚠️ AI model error: {e}")

# # ─────────────────────────── Main App Logic ───────────────────────────

# def main():
#     if "user_stats" not in st.session_state: st.session_state.user_stats = {}
#     if "lottie_logo" not in st.session_state: st.session_state.lottie_logo = load_lottie(LOTTIE_PATH)
    
#     waste_info = ensure_waste_info()
#     classes = list(waste_info.keys())
        
#     with st.sidebar:
#         st.title("♻️ Eco-Sorter")
#         page_options = {"Classifier": "🖼️", "Sorting Game": "🎮", "Leaderboard": "🏆", "Nearby Bins": "📍", "Material Hub": "🔬", "Recycling Q&A": "🤖"}
#         choice = st.radio("Navigation", page_options.keys(), format_func=lambda x: f"{page_options[x]} {x}", on_change=lambda: st.session_state.pop('last_classification', None))
        
#         st.markdown("---")
#         # ✨ NEW FEATURE: "Did You Know?" Snippets
#         did_you_know_facts = [
#             "Recycling one aluminum can saves enough energy to run a TV for 3 hours.",
#             "The U.S. throws away enough plastic bottles in a year to circle the Earth four times.",
#             "Glass is infinitely recyclable and never loses its quality.",
#             "About 85% of textile waste in the U.S. ends up in landfills, but most of it can be recycled.",
#             "Decomposition of paper in a landfill produces methane, a greenhouse gas 21 times more potent than carbon dioxide.",
#             "Recycling 1 ton of paper saves 17 mature trees, 7,000 gallons of water, and 3 cubic yards of landfill space."
#         ]
#         st.info(f"**Did you know?**\n\n{random.choice(did_you_know_facts)}", icon="💡")
        
#         st.markdown("---")
#         st.info("Developed for a greener planet.")

#     page_renderers = {
#         "Classifier": lambda: render_classifier_page(load_model(), waste_info, classes),
#         "Sorting Game": render_sorting_game_page,
#         "Leaderboard": render_leaderboard_page,
#         "Nearby Bins": lambda: render_nearby_bins_page(classes),
#         "Material Hub": lambda: render_material_hub_page(waste_info),
#         "Recycling Q&A": render_qna_page,
#     }
#     page_renderers[choice]()

# if __name__ == "__main__":
#     main()





# # MUST be first Streamlit command
# from __future__ import annotations
# import streamlit as st
# st.set_page_config(page_title="♻️ Eco-Sorter", page_icon="♻️", layout="wide", initial_sidebar_state="expanded")

# """
# Waste Classification System – Professional Edition v4 (Corrected and Enhanced)
# Compatible with Python 3.10-3.12
# """
# import json
# import os
# import random
# from collections import Counter
# from pathlib import Path
# from typing import Any, Dict, List, Tuple

# import numpy as np
# import plotly.express as px
# import requests
# import tensorflow as tf
# from dotenv import load_dotenv
# from geopy.geocoders import Nominatim
# from google.generativeai import GenerativeModel, configure
# from streamlit_lottie import st_lottie
# from streamlit_sortables import sort_items
# import stats_manager

# # ─────────────────────────── Configuration & Initialisation ───────────────────────────

# APP_DIR = Path(__file__).resolve().parent
# MODEL_PATH = APP_DIR / "best_waste_model_5_08.keras"
# WASTE_INFO_FILE = APP_DIR / "waste_info.json"
# LOTTIE_PATH = APP_DIR / "logo.json"

# load_dotenv()
# GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
# if GOOGLE_API_KEY:
#     configure(api_key=GOOGLE_API_KEY)

# # CORRECTED: Data structure is a Dict of Lists to match your original format and prevent AttributeErrors.
# # New information is added to the end of each list.
# # Index mapping: [0:desc, 1:vid1, 2:vid2, 3:tip, 4:recycled_into, 5:energy_saved]
# DEFAULT_WASTE_INFO: Dict[str, List[Any]] = {
#     "Cardboard": [
#         "<p>Cardboard waste includes packaging boxes, cartons, and other thick paperboard materials.</p>",
#         "L4o6WfW-b-k", "PFrf5KfQbkE", 
#         "Flatten boxes before recycling.", 
#         "New Cardboard, Paper Products", 70
#     ],
#     "Food Organics": [
#         "<p>Organic waste includes food scraps, vegetable peels, and other biodegradable waste.</p>",
#         "1wI5N9AA5v4", "ZzvC6J5tntA", 
#         "Start a compost bin!", 
#         "Compost, Soil Amendment", 0
#     ],
#     "Glass": [
#         "<p>Glass waste includes bottles, jars, and broken glass containers.</p>",
#         "3xFzY9yEo30", "8QnAZtGZk30", 
#         "Glass is infinitely recyclable!", 
#         "New Bottles, Fiberglass", 30
#     ],
#     "Metal": [
#         "<p>Metal waste includes aluminum cans, tin containers, and other metal scraps.</p>",
#         "wWadJxCsCJA", "bQX9znJOEuU", 
#         "Recycle all metal cans.", 
#         "New Cans, Car Parts", 95
#     ],
#     "Miscellaneous Trash": [
#         "<p>Miscellaneous trash includes non-recyclable or contaminated items like dirty tissues, sanitary products, and mixed waste.</p>",
#         "MFzoeHlzK1w", "x6rFsxD6OcE", 
#         "Dispose of properly to avoid contamination.", 
#         "Landfill", 0
#     ],
#     "Paper": [
#         "<p>Paper waste includes newspapers, notebooks, magazines, and flyers.</p>",
#         "6H7v8K9P7aQ", "c_fH7e-6YgU", 
#         "Go digital with bills.", 
#         "New Paper, Insulation", 60
#     ],
#     "Plastic": [
#         "<p>Plastic waste includes bottles, containers, bags, and packaging materials.</p>",
#         "SgTqV-6n4O0", "oS9HyzDRbP8", 
#         "Use reusable bottles/bags.", 
#         "Fleece, Furniture", 88
#     ],
#     "Textile Trash": [
#         "<p>Textile waste includes old clothes, fabric scraps, and worn-out garments.</p>",
#         "abY4Z_2QXKo", "YdeLz_PeDOU", 
#         "Donate or repurpose.", 
#         "Rags, Insulation", 0
#     ],
#     "Vegetation": [
#         "<p>Vegetation waste includes grass clippings, branches, leaves, and yard trimmings.</p>",
#         "zK0q_UW8a7g", "vJKHdzIYF2g", 
#         "Compost garden waste when possible.", 
#         "Mulch, Compost", 0
#     ]
# }

# # ─────────────────────────── Data Loading & Caching ───────────────────────────

# def ensure_waste_info() -> Dict[str, List[Any]]:
#     if not WASTE_INFO_FILE.exists():
#         WASTE_INFO_FILE.write_text(json.dumps(DEFAULT_WASTE_INFO, indent=4))
#     return json.loads(WASTE_INFO_FILE.read_text())

# @st.cache_resource(show_spinner="Loading classification model...")
# def load_model() -> tf.keras.Model:
#     return tf.keras.models.load_model(MODEL_PATH)

# @st.cache_data(show_spinner=False)
# def load_lottie(path: Path) -> Dict:
#     return json.loads(path.read_text(encoding="utf-8"))

# @st.cache_resource
# def load_class_names():
#     with open("class_names_5_08.json", "r") as f:
#         return json.load(f)

# model = load_model()
# class_names = load_class_names()
# img_size = (224, 224)

# # Predict function
# def classify_waste(img, model, classes):
#     img = img.resize(img_size)
#     img_array = tf.keras.preprocessing.image.img_to_array(img)
#     img_array = tf.expand_dims(img_array, 0)  # Add batch dimension
#     predictions = model.predict(img_array)
#     predicted_class = classes[np.argmax(predictions)]
#     confidence = float(np.max(predictions))
#     return predicted_class, confidence

# @st.cache_data(show_spinner=False)
# def get_decomposition_data() -> Dict[str, float]:
#     return {"Batteries": 100, "Clothes": 5, "E‑waste": 500, "Glass": 4000, "Light Bulbs": 200, "Metal": 50, "Organic": 0.1, "Paper": 0.1, "Plastic": 500}

# # NOTICE 1 respected: This is your original, unchanged function logic.
# @st.cache_data(show_spinner=False, ttl=3600)
# def get_recycling_sites(lat: float, lon: float, radius_km: int = 10) -> List[Dict[str, Any]]:
#     overpass_url = "https://overpass-api.de/api/interpreter"
#     radius_m = radius_km * 1000
#     query = f"""
#     [out:json][timeout:25];
#     (
#       nwr(around:{radius_m},{lat},{lon})["amenity"~"recycling|waste_disposal|waste_transfer_station"];
#       nwr(around:{radius_m},{lat},{lon})["recycling_type"];
#       nwr(around:{radius_m},{lat},{lon})["waste"];
#     );
#     out center tags 100;
#     """
#     try:
#         res = requests.post(overpass_url, data=query, timeout=30)
#         res.raise_for_status()
#         data = res.json()
#     except Exception: return []
#     sites, seen = [], set()
#     for el in data.get("elements", []):
#         lat_e, lon_e = el.get("lat") or el.get("center", {}).get("lat"), el.get("lon") or el.get("center", {}).get("lon")
#         if lat_e is None or lon_e is None: continue
#         tags = el.get("tags", {})
#         name = tags.get("name") or tags.get("operator") or "Recycling Site"
#         addr = ", ".join(p for p in [tags.get("addr:housenumber"), tags.get("addr:street"), tags.get("addr:city")] if p)
#         key = (round(lat_e, 6), round(lon_e, 6))
#         if key not in seen:
#             sites.append({"name": name, "lat": lat_e, "lon": lon_e, "address": addr or name})
#             seen.add(key)
#     return sites[:100]

# # ─────────────────────────── UI Page Renderers ───────────────────────────

# def render_classifier_page(model: tf.keras.Model, waste_info: Dict, classes: List[str]):
#     st.title("🖼️ Waste Image Classifier")
#     st.markdown("Upload a single image for detailed tips, or toggle **'Scan Your Bin'** to classify multiple items at once.")
    
#     # ✨ NEW: Toggle for "Scan Your Bin" mode
#     is_bulk_scan = st.toggle("Scan Your Bin (Multiple Images)")
#     st.markdown("---")

#     # --- SINGLE IMAGE MODE ---
#     if not is_bulk_scan:
#         input_type = st.radio("Input method", ["Upload", "Camera"], horizontal=True, key="single_input")
#         img_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"]) if input_type == "Upload" else st.camera_input("Capture an image")

#         if not img_file:
#             st_lottie(st.session_state.lottie_logo, height=260, key="lottie_main_single")
#             st.info("Upload or capture an image to begin.")
#         else:
#             col1, col2 = st.columns([0.8, 1])
#             with col1: 
#                 # FIXED: Removed use_container_width parameter
#                 st.image(img_file, width=300)  # Set fixed width instead
#             with col2:
#                 if st.button("Classify Waste 🔍", type="primary", use_container_width=True):
#                     st.session_state.pop('bulk_scan_results', None) # Clear other mode's results
#                     label, conf = classify_waste(img_file, model, classes)
#                     st.session_state.last_classification = {"label": label, "conf": conf, "img_name": getattr(img_file, 'name', 'camera_capture.jpg')}
#                     st.session_state.user_stats["classified"] = st.session_state.user_stats.get("classified", 0) + 1
#                     stats_manager.update_global_stats(classified_increment=1)
#                     st.rerun()

#         if 'last_classification' in st.session_state and st.session_state.last_classification:
#             res = st.session_state.last_classification
#             label, conf, img_name = res["label"], res["conf"], res["img_name"]
            
#             if conf > 0.85: st.success(f"**Prediction:** {label}  (Confidence: {conf:.1%})")
#             else: st.warning(f"**Prediction:** {label}  (Confidence: {conf:.1%}) - _This is a best guess._")

#             info = waste_info.get(label, [])
#             if len(info) > 3: st.info(f"🍃 **Eco-Tip:** {info[3]}", icon="💡")
#             if len(info) > 0: st.markdown(info[0], unsafe_allow_html=True)
            
#             with st.expander("Explore More"):
#                 if len(info) > 1 and info[1]: st.video(f"https://www.youtube.com/watch?v={info[1]}")
#                 if len(info) > 2 and info[2]: st.video(f"https://www.youtube.com/watch?v={info[2]}")

#             st.subheader("Was this correct?")
#             fb_col1, fb_col2, _ = st.columns([1,1,3])
#             if fb_col1.button("✔️ Yes", use_container_width=True): st.success("Thanks for the feedback!")
#             if fb_col2.button("❌ No", use_container_width=True):
#                 stats_manager.log_misclassification(img_name, label)
#                 st.info("Thank you! This feedback will be used to improve the model.")
    
#     # --- ✨ NEW: BULK SCAN MODE ---
#     else:
#         st.info("Upload all the images from your bin at once for a complete analysis.", icon="🗑️")
#         img_files = st.file_uploader("Upload images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        
#         if not img_files:
#             st_lottie(st.session_state.lottie_logo, height=260, key="lottie_main_bulk")
#             st.info("Upload one or more images to scan your bin.")
#         else:
#             st.write(f"You've uploaded {len(img_files)} images.")
#             if st.button("Analyze Bin Contents 🔬", type="primary", use_container_width=True):
#                 st.session_state.pop('last_classification', None) # Clear other mode's results
#                 progress_bar = st.progress(0, text="Analyzing images...")
#                 results_counter = Counter()
                
#                 for i, img_file in enumerate(img_files):
#                     label, _ = classify_waste(img_file, model, classes)
#                     results_counter[label] += 1
#                     progress_bar.progress((i + 1) / len(img_files), text=f"Analyzing image {i+1}/{len(img_files)}...")
                
#                 st.session_state.bulk_scan_results = dict(results_counter)
#                 stats_manager.update_global_stats(classified_increment=len(img_files))
#                 progress_bar.empty()
#                 st.rerun()

#         if 'bulk_scan_results' in st.session_state and st.session_state.bulk_scan_results:
#             results = st.session_state.bulk_scan_results
#             st.subheader("Bin Analysis Report")
            
#             sorted_results = sorted(results.items(), key=lambda item: item[1], reverse=True)
            
#             col1, col2 = st.columns(2)
#             with col1:
#                 st.markdown("##### Summary:")
#                 for label, count in sorted_results:
#                     st.markdown(f"- **{label}:** {count} item(s)")
#             with col2:
#                 fig = px.pie(names=[k for k,v in sorted_results], values=[v for k,v in sorted_results], title='Bin Composition')
#                 st.plotly_chart(fig, use_container_width=True)

#             if st.button("Scan Again", use_container_width=True):
#                 st.session_state.pop('bulk_scan_results', None)
#                 st.rerun()

# # NOTICE 1 respected: This is your original, unchanged function logic.
# def render_sorting_game_page():
#     st.title("🎮 Waste Sorting Challenge")
#     MASTER = {"🍌": "Organic", "🍎": "Organic", "🍾": "Plastic", "🧴": "Plastic", "📰": "Paper", "📦": "Paper", "🫙": "Glass", "🍷": "Glass", "🥫": "Metal", "🔩": "Metal", "📱": "E‑waste", "💻": "E‑waste", "💡": "Light Bulbs", "🔦": "Light Bulbs", "👕": "Clothes", "👖": "Clothes", "🔋": "Batteries", "🪫": "Batteries"}
#     BIN_ORDER = ["Organic", "Plastic", "Paper", "Glass", "Metal", "E‑waste", "Light Bulbs", "Clothes", "Batteries"]
    
#     if "sg_items" not in st.session_state:
#         st.session_state.sg_items = random.sample(list(MASTER.items()), 8)
#         st.session_state.sg_bins = [{"header": "Unsorted Items", "items": [i for i, _ in st.session_state.sg_items]}] + [{"header": b, "items": []} for b in BIN_ORDER]
#         st.session_state.sg_checked = False

#     if not st.session_state.sg_checked:
#         st.markdown("Drag each item into the correct bin below. Good luck!")
#         st.session_state.sg_bins = sort_items(st.session_state.sg_bins, multi_containers=True, direction="horizontal")
#         if st.button("✅ Check Answers", use_container_width=True, type="primary"):
#             st.session_state.sg_checked = True
#             st.rerun()
#     else:
#         correct_map, score = dict(st.session_state.sg_items), 0
#         for container in st.session_state.sg_bins:
#             for itm in container["items"]:
#                 if container["header"] == correct_map.get(itm): score += 1
#         st.subheader(f"📝 Your Score: {score} / 8")
#         if score > st.session_state.user_stats.get("game_high_score", 0):
#             st.session_state.user_stats["game_high_score"] = score
#         if score == 8: st.balloons(); st.success("🏆 Perfect! Add your score to the leaderboard!")
        
#         with st.form("leaderboard_form"):
#             username = st.text_input("Enter your name for the leaderboard", max_chars=12)
#             if st.form_submit_button("Submit Score"):
#                 if username.strip():
#                     stats_manager.add_to_leaderboard(username.strip(), score)
#                     st.success(f"Score for {username} submitted!")
#                 else: st.warning("Please enter a name.")

#         if st.button("🔄 Play Again", use_container_width=True):
#             for key in ["sg_items", "sg_bins", "sg_checked", "sg_submitted"]: st.session_state.pop(key, None)
#             st.rerun()

# def render_leaderboard_page():
#     st.title("🏆 Community Leaderboard")
#     st.markdown("See the top scores from players around the world!")
#     scores = stats_manager.get_leaderboard()
#     if not scores: st.info("The leaderboard is empty. Be the first to submit a score!")
#     else:
#         for i, entry in enumerate(scores):
#             rank_icon = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"**{i+1}.**"
#             st.markdown(f"### {rank_icon} `{entry['username']}` — Score: **{entry['score']}**")

# def render_material_hub_page(waste_info: dict):
#     st.title("🔬 Material Hub & Decomposition Timeline")
#     st.markdown("Explore the lifecycle of different materials.")
    
#     decomp_data = get_decomposition_data()
#     tabs = st.tabs(["**Decomposition Chart**"] + [f"**{k}**" for k in waste_info.keys()])
    
#     with tabs[0]:
#         st.subheader("Comparative Decomposition Timeline")
#         use_log_scale = st.checkbox("Use logarithmic scale", value=True)
#         fig = px.bar(x=decomp_data.keys(), y=decomp_data.values(), log_y=use_log_scale, labels={"x": "Waste Type", "y": "Years to Decompose"}, text_auto=True)
#         st.plotly_chart(fig, use_container_width=True)

#     for i, (waste_type, info) in enumerate(waste_info.items()):
#         with tabs[i+1]:
#             st.header(waste_type)
#             st.markdown(f"#### Estimated Decomposition Time: **{decomp_data.get(waste_type, 'N/A')} years**")
#             col1, col2 = st.columns(2)
#             if len(info) > 4: col1.metric("Recycled Into", info[4])
#             if len(info) > 5 and info[5] > 0: col2.metric("Energy Saved by Recycling", f"{info[5]}%")
#             if len(info) > 3: st.info(f"💡 **Eco-Tip:** {info[3]}")

# # NOTICE 1 respected: This is your original, unchanged function logic.
# def get_recycling_sites(lat: float, lon: float, radius_km: int = 10) -> list[dict]:
#     overpass_url = "https://overpass-api.de/api/interpreter"
#     radius_m = int(radius_km * 1000)

#     query = f"""
#     [out:json][timeout:25];
#     (
#       node["amenity"="recycling"](around:{radius_m},{lat},{lon});
#       way["amenity"="recycling"](around:{radius_m},{lat},{lon});
#       rel["amenity"="recycling"](around:{radius_m},{lat},{lon});
#     );
#     out center tags;
#     """

#     try:
#         res = requests.post(overpass_url, data=query, timeout=30)
#         res.raise_for_status()
#         data = res.json()
#     except Exception as e:
#         st.error(f"Overpass API request failed: {e}")
#         return []

#     from geopy.geocoders import Nominatim
#     from geopy.extra.rate_limiter import RateLimiter
#     geolocator = Nominatim(user_agent="waste_locator_reverse")
#     reverse = RateLimiter(geolocator.reverse, min_delay_seconds=1)

#     sites = []
#     for el in data.get("elements", []):
#         lat_e = el.get("lat") or el.get("center", {}).get("lat")
#         lon_e = el.get("lon") or el.get("center", {}).get("lon")
#         if lat_e is None or lon_e is None:
#             continue

#         tags = el.get("tags", {})
#         name = tags.get("name") or tags.get("operator") or "Recycling Site"

#         # If no address from tags, use reverse geocoding
#         addr_parts = [
#             tags.get("addr:housenumber"),
#             tags.get("addr:street"),
#             tags.get("addr:suburb"),
#             tags.get("addr:city"),
#             tags.get("addr:state"),
#             tags.get("addr:postcode"),
#         ]
#         address = ", ".join(part for part in addr_parts if part)

#         if not address:
#             try:
#                 location = reverse((lat_e, lon_e), exactly_one=True, language="en")
#                 address = location.address if location else "Address not available"
#             except Exception:
#                 address = "Address not available"

#         sites.append({
#             "name": name,
#             "lat": lat_e,
#             "lon": lon_e,
#             "address": address,
#             "tags": tags
#         })

#     # Remove duplicates
#     seen = set()
#     unique_sites = []
#     for s in sites:
#         key = (round(s["lat"], 6), round(s["lon"], 6))
#         if key not in seen:
#             seen.add(key)
#             unique_sites.append(s)
#     return unique_sites

# from streamlit_geolocation import streamlit_geolocation

# def render_nearby_bins_page(classes: list[str]) -> None:
#     st.title("📍 Nearby Recycling & Drop‑off Centres")
#     st.markdown("Find a disposal site near you. **Use your current location** or **search by city**.")

#     location = streamlit_geolocation()
#     use_current_loc = st.toggle(
#         "Use my current location",
#         value=bool(location and location.get("latitude"))
#     )

#     lat = lon = None
#     city = None

#     if use_current_loc and location.get("latitude"):
#         lat, lon = location["latitude"], location["longitude"]
#         st.success(f"Using your location: `{lat:.4f}, {lon:.4f}`")
#     else:
#         city = st.text_input("Enter a city or locality")
#         if st.button("🔍 Search City", use_container_width=True):
#             geoloc = Nominatim(user_agent="waste_locator_streamlit")
#             loc = geoloc.geocode(city)
#             if loc:
#                 lat, lon = loc.latitude, loc.longitude
#                 st.success(f"Found location: `{lat:.4f}, {lon:.4f}`")
#             else:
#                 st.warning("City not found. Try a nearby city or correct spelling.")

#     radius = st.slider("Search radius (km)", 2, 50, 10)
#     waste_filter = st.selectbox("Filter by waste type (optional)", ["All"] + classes, index=0)

#     if lat and lon:
#         with st.spinner(f"Searching within {radius} km..."):
#             sites = get_recycling_sites(lat, lon, radius)

#         if not sites:
#             st.info("No recycling sites found in this area.")
#             return

#         if waste_filter != "All":
#             sites = [s for s in sites if waste_filter.lower() in str(s["tags"]).lower()]

#         st.success(f"Found **{len(sites)}** recycling site(s).")

#         st.map({"lat": [s["lat"] for s in sites], "lon": [s["lon"] for s in sites]})

#         for s in sites:
#             maps_url = f"https://www.google.com/maps/search/?api=1&query={s['lat']},{s['lon']}"
#             st.markdown(
#                 f"**{s['name']}**\n"
#                 f"- 📍 {s['address']}  \n"
#                 f"[🗺️ Directions]({maps_url})",
#                 unsafe_allow_html=True
#             )


# # NOTICE 1 respected: This is your original, unchanged function logic.
# def render_qna_page():
#     st.title("🤖 Recycling Q&A with Gemini")
#     if not GOOGLE_API_KEY:
#         st.error("This feature requires a `GOOGLE_API_KEY`.")
#         return
#     if "messages" not in st.session_state:
#         st.session_state.messages = [{"role": "assistant", "content": "Hi! How can I help?"}]
#     for msg in st.session_state.messages:
#         with st.chat_message(msg["role"]): st.markdown(msg["content"])
    
#     system_prompt = "You are a helpful, expert assistant on waste management and recycling named 'Eco'. Provide clear, concise, and actionable advice. Use emojis."
#     if prompt := st.chat_input("Ask your question..."):
#         st.session_state.messages.append({"role": "user", "content": prompt})
#         with st.chat_message("user"): st.markdown(prompt)
#         with st.spinner("Eco is thinking..."):
#             try:
#                 model = GenerativeModel("gemini-1.5-flash")
#                 response = model.generate_content(system_prompt + "\n\n" + json.dumps(st.session_state.messages))
#                 st.session_state.messages.append({"role": "assistant", "content": response.text})
#                 with st.chat_message("assistant"): st.markdown(response.text)
#             except Exception as e: st.error(f"⚠️ AI model error: {e}")

# # ─────────────────────────── Main App Logic ───────────────────────────

# def main():
#     if "user_stats" not in st.session_state: st.session_state.user_stats = {}
#     if "lottie_logo" not in st.session_state: st.session_state.lottie_logo = load_lottie(LOTTIE_PATH)
    
#     waste_info = ensure_waste_info()
#     classes = list(waste_info.keys())
        
#     with st.sidebar:
#         st.title("♻️ Eco-Sorter")
#         page_options = {"Classifier": "🖼️", "Sorting Game": "🎮", "Leaderboard": "🏆", "Nearby Bins": "📍", "Material Hub": "🔬", "Recycling Q&A": "🤖"}
#         choice = st.radio("Navigation", page_options.keys(), format_func=lambda x: f"{page_options[x]} {x}", on_change=lambda: st.session_state.pop('last_classification', None))
        
#         st.markdown("---")
#         # ✨ NEW FEATURE: "Did You Know?" Snippets
#         did_you_know_facts = [
#             "Recycling one aluminum can saves enough energy to run a TV for 3 hours.",
#             "The U.S. throws away enough plastic bottles in a year to circle the Earth four times.",
#             "Glass is infinitely recyclable and never loses its quality.",
#             "About 85% of textile waste in the U.S. ends up in landfills, but most of it can be recycled.",
#             "Decomposition of paper in a landfill produces methane, a greenhouse gas 21 times more potent than carbon dioxide.",
#             "Recycling 1 ton of paper saves 17 mature trees, 7,000 gallons of water, and 3 cubic yards of landfill space."
#         ]
#         st.info(f"**Did you know?**\n\n{random.choice(did_you_know_facts)}", icon="💡")
        
#         st.markdown("---")
#         st.info("Developed for a greener planet.")

#     page_renderers = {
#         "Classifier": lambda: render_classifier_page(load_model(), waste_info, classes),
#         "Sorting Game": render_sorting_game_page,
#         "Leaderboard": render_leaderboard_page,
#         "Nearby Bins": lambda: render_nearby_bins_page(classes),
#         "Material Hub": lambda: render_material_hub_page(waste_info),
#         "Recycling Q&A": render_qna_page,
#     }
#     page_renderers[choice]()

# if __name__ == "__main__":
#     main()



# MUST be first Streamlit command
from __future__ import annotations
import streamlit as st
st.set_page_config(page_title="♻️ Eco-Sorter", page_icon="♻️", layout="wide", initial_sidebar_state="expanded")

"""
Waste Classification System – Professional Edition v4 (Corrected and Enhanced)
Compatible with Python 3.10-3.12
"""
import json
import os
import random
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple
from PIL import Image  # Added PIL import

import numpy as np
import plotly.express as px
import requests
import tensorflow as tf
from dotenv import load_dotenv
from geopy.geocoders import Nominatim
from google.generativeai import GenerativeModel, configure
from streamlit_lottie import st_lottie
from streamlit_sortables import sort_items
import stats_manager

# ─────────────────────────── Configuration & Initialisation ───────────────────────────

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "best_waste_model_5_08.keras"
WASTE_INFO_FILE = APP_DIR / "waste_info.json"
LOTTIE_PATH = APP_DIR / "logo.json"

load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
if GOOGLE_API_KEY:
    configure(api_key=GOOGLE_API_KEY)

# CORRECTED: Data structure is a Dict of Lists to match your original format and prevent AttributeErrors.
# New information is added to the end of each list.
# Index mapping: [0:desc, 1:vid1, 2:vid2, 3:tip, 4:recycled_into, 5:energy_saved]
DEFAULT_WASTE_INFO: Dict[str, List[Any]] = {
    "Cardboard": [
        "<p>Cardboard waste includes packaging boxes, cartons, and other thick paperboard materials.</p>",
        "L4o6WfW-b-k", "PFrf5KfQbkE", 
        "Flatten boxes before recycling.", 
        "New Cardboard, Paper Products", 70
    ],
    "Food Organics": [
        "<p>Organic waste includes food scraps, vegetable peels, and other biodegradable waste.</p>",
        "1wI5N9AA5v4", "ZzvC6J5tntA", 
        "Start a compost bin!", 
        "Compost, Soil Amendment", 0
    ],
    "Glass": [
        "<p>Glass waste includes bottles, jars, and broken glass containers.</p>",
        "3xFzY9yEo30", "8QnAZtGZk30", 
        "Glass is infinitely recyclable!", 
        "New Bottles, Fiberglass", 30
    ],
    "Metal": [
        "<p>Metal waste includes aluminum cans, tin containers, and other metal scraps.</p>",
        "wWadJxCsCJA", "bQX9znJOEuU", 
        "Recycle all metal cans.", 
        "New Cans, Car Parts", 95
    ],
    "Miscellaneous Trash": [
        "<p>Miscellaneous trash includes non-recyclable or contaminated items like dirty tissues, sanitary products, and mixed waste.</p>",
        "MFzoeHlzK1w", "x6rFsxD6OcE", 
        "Dispose of properly to avoid contamination.", 
        "Landfill", 0
    ],
    "Paper": [
        "<p>Paper waste includes newspapers, notebooks, magazines, and flyers.</p>",
        "6H7v8K9P7aQ", "c_fH7e-6YgU", 
        "Go digital with bills.", 
        "New Paper, Insulation", 60
    ],
    "Plastic": [
        "<p>Plastic waste includes bottles, containers, bags, and packaging materials.</p>",
        "SgTqV-6n4O0", "oS9HyzDRbP8", 
        "Use reusable bottles/bags.", 
        "Fleece, Furniture", 88
    ],
    "Textile Trash": [
        "<p>Textile waste includes old clothes, fabric scraps, and worn-out garments.</p>",
        "abY4Z_2QXKo", "YdeLz_PeDOU", 
        "Donate or repurpose.", 
        "Rags, Insulation", 0
    ],
    "Vegetation": [
        "<p>Vegetation waste includes grass clippings, branches, leaves, and yard trimmings.</p>",
        "zK0q_UW8a7g", "vJKHdzIYF2g", 
        "Compost garden waste when possible.", 
        "Mulch, Compost", 0
    ]
}

# ─────────────────────────── Data Loading & Caching ───────────────────────────

def ensure_waste_info() -> Dict[str, List[Any]]:
    if not WASTE_INFO_FILE.exists():
        WASTE_INFO_FILE.write_text(json.dumps(DEFAULT_WASTE_INFO, indent=4))
    return json.loads(WASTE_INFO_FILE.read_text())

@st.cache_resource(show_spinner="Loading classification model...")
def load_model() -> tf.keras.Model:
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_data(show_spinner=False)
def load_lottie(path: Path) -> Dict:
    return json.loads(path.read_text(encoding="utf-8"))

@st.cache_resource
def load_class_names():
    with open("class_names_5_08.json", "r") as f:
        return json.load(f)

model = load_model()
class_names = load_class_names()
img_size = (224, 224)

# Predict function - FIXED with PIL conversion
def classify_waste(img_file, model, classes):
    img = Image.open(img_file)  # Convert to PIL Image
    img = img.resize(img_size)
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = tf.expand_dims(img_array, 0)  # Add batch dimension
    predictions = model.predict(img_array)
    predicted_class = classes[np.argmax(predictions)]
    confidence = float(np.max(predictions))
    return predicted_class, confidence

@st.cache_data(show_spinner=False)
def get_decomposition_data() -> Dict[str, float]:
    return {"Batteries": 100, "Clothes": 5, "E‑waste": 500, "Glass": 4000, "Light Bulbs": 200, "Metal": 50, "Organic": 0.1, "Paper": 0.1, "Plastic": 500}

# NOTICE 1 respected: This is your original, unchanged function logic.
@st.cache_data(show_spinner=False, ttl=3600)
def get_recycling_sites(lat: float, lon: float, radius_km: int = 10) -> List[Dict[str, Any]]:
    overpass_url = "https://overpass-api.de/api/interpreter"
    radius_m = radius_km * 1000
    query = f"""
    [out:json][timeout:25];
    (
      nwr(around:{radius_m},{lat},{lon})["amenity"~"recycling|waste_disposal|waste_transfer_station"];
      nwr(around:{radius_m},{lat},{lon})["recycling_type"];
      nwr(around:{radius_m},{lat},{lon})["waste"];
    );
    out center tags 100;
    """
    try:
        res = requests.post(overpass_url, data=query, timeout=30)
        res.raise_for_status()
        data = res.json()
    except Exception: return []
    sites, seen = [], set()
    for el in data.get("elements", []):
        lat_e, lon_e = el.get("lat") or el.get("center", {}).get("lat"), el.get("lon") or el.get("center", {}).get("lon")
        if lat_e is None or lon_e is None: continue
        tags = el.get("tags", {})
        name = tags.get("name") or tags.get("operator") or "Recycling Site"
        addr = ", ".join(p for p in [tags.get("addr:housenumber"), tags.get("addr:street"), tags.get("addr:city")] if p)
        key = (round(lat_e, 6), round(lon_e, 6))
        if key not in seen:
            sites.append({"name": name, "lat": lat_e, "lon": lon_e, "address": addr or name})
            seen.add(key)
    return sites[:100]

# ─────────────────────────── UI Page Renderers ───────────────────────────

def render_classifier_page(model: tf.keras.Model, waste_info: Dict, classes: List[str]):
    st.title("🖼️ Waste Image Classifier")
    st.markdown("Upload a single image for detailed tips, or toggle **'Scan Your Bin'** to classify multiple items at once.")
    
    # ✨ NEW: Toggle for "Scan Your Bin" mode
    is_bulk_scan = st.toggle("Scan Your Bin (Multiple Images)")
    st.markdown("---")

    # --- SINGLE IMAGE MODE ---
    if not is_bulk_scan:
        input_type = st.radio("Input method", ["Upload", "Camera"], horizontal=True, key="single_input")
        img_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"]) if input_type == "Upload" else st.camera_input("Capture an image")

        if not img_file:
            st_lottie(st.session_state.lottie_logo, height=260, key="lottie_main_single")
            st.info("Upload or capture an image to begin.")
        else:
            col1, col2 = st.columns([0.8, 1])
            with col1: 
                # Reset file pointer before display
                img_file.seek(0)
                st.image(img_file, width=300)  # Set fixed width instead
            with col2:
                if st.button("Classify Waste 🔍", type="primary", use_container_width=True):
                    # Reset file pointer before classification
                    img_file.seek(0)
                    st.session_state.pop('bulk_scan_results', None) # Clear other mode's results
                    label, conf = classify_waste(img_file, model, classes)
                    st.session_state.last_classification = {"label": label, "conf": conf, "img_name": getattr(img_file, 'name', 'camera_capture.jpg')}
                    st.session_state.user_stats["classified"] = st.session_state.user_stats.get("classified", 0) + 1
                    stats_manager.update_global_stats(classified_increment=1)
                    st.rerun()

        if 'last_classification' in st.session_state and st.session_state.last_classification:
            res = st.session_state.last_classification
            label, conf, img_name = res["label"], res["conf"], res["img_name"]
            
            if conf > 0.85: st.success(f"**Prediction:** {label}  (Confidence: {conf:.1%})")
            else: st.warning(f"**Prediction:** {label}  (Confidence: {conf:.1%}) - _This is a best guess._")

            info = waste_info.get(label, [])
            if len(info) > 3: st.info(f"🍃 **Eco-Tip:** {info[3]}", icon="💡")
            if len(info) > 0: st.markdown(info[0], unsafe_allow_html=True)
            
            # with st.expander("Explore More"):
            #     if len(info) > 1 and info[1]: st.video(f"https://www.youtube.com/watch?v={info[1]}")
            #     if len(info) > 2 and info[2]: st.video(f"https://www.youtube.com/watch?v={info[2]}")
            with st.expander("Explore More"):
            # Helper to safely handle both raw IDs and full URLs
                def show_youtube(video_ref):
                    if not video_ref:
                        return

                    # If it's already a full YouTube URL, use as-is
                    if isinstance(video_ref, str) and (
                        "youtube.com" in video_ref or "youtu.be" in video_ref
                    ):
                        url = video_ref
                    else:
                        # Assume it's a video ID
                        url = f"https://www.youtube.com/watch?v={video_ref}"

                    st.video(url)

                if len(info) > 1:
                    show_youtube(info[1])
                if len(info) > 2:
                    show_youtube(info[2])

            st.subheader("Was this correct?")
            fb_col1, fb_col2, _ = st.columns([1,1,3])
            if fb_col1.button("✔️ Yes", use_container_width=True): st.success("Thanks for the feedback!")
            if fb_col2.button("❌ No", use_container_width=True):
                stats_manager.log_misclassification(img_name, label)
                st.info("Thank you! This feedback will be used to improve the model.")
    
    # --- ✨ NEW: BULK SCAN MODE ---
    else:
        st.info("Upload all the images from your bin at once for a complete analysis.", icon="🗑️")
        img_files = st.file_uploader("Upload images", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
        
        if not img_files:
            st_lottie(st.session_state.lottie_logo, height=260, key="lottie_main_bulk")
            st.info("Upload one or more images to scan your bin.")
        else:
            st.write(f"You've uploaded {len(img_files)} images.")
            if st.button("Analyze Bin Contents 🔬", type="primary", use_container_width=True):
                st.session_state.pop('last_classification', None) # Clear other mode's results
                progress_bar = st.progress(0, text="Analyzing images...")
                results_counter = Counter()
                
                for i, img_file in enumerate(img_files):
                    # Reset file pointer before processing
                    img_file.seek(0)
                    label, _ = classify_waste(img_file, model, classes)
                    results_counter[label] += 1
                    progress_bar.progress((i + 1) / len(img_files), text=f"Analyzing image {i+1}/{len(img_files)}...")
                
                st.session_state.bulk_scan_results = dict(results_counter)
                stats_manager.update_global_stats(classified_increment=len(img_files))
                progress_bar.empty()
                st.rerun()

        if 'bulk_scan_results' in st.session_state and st.session_state.bulk_scan_results:
            results = st.session_state.bulk_scan_results
            st.subheader("Bin Analysis Report")
            
            sorted_results = sorted(results.items(), key=lambda item: item[1], reverse=True)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("##### Summary:")
                for label, count in sorted_results:
                    st.markdown(f"- **{label}:** {count} item(s)")
            with col2:
                fig = px.pie(names=[k for k,v in sorted_results], values=[v for k,v in sorted_results], title='Bin Composition')
                st.plotly_chart(fig, use_container_width=True)

            if st.button("Scan Again", use_container_width=True):
                st.session_state.pop('bulk_scan_results', None)
                st.rerun()

# NOTICE 1 respected: This is your original, unchanged function logic.
def render_sorting_game_page():
    st.title("🎮 Waste Sorting Challenge")
    MASTER = {"🍌": "Organic", "🍎": "Organic", "🍾": "Plastic", "🧴": "Plastic", "📰": "Paper", "📦": "Paper", "🫙": "Glass", "🍷": "Glass", "🥫": "Metal", "🔩": "Metal", "📱": "E‑waste", "💻": "E‑waste", "💡": "Light Bulbs", "🔦": "Light Bulbs", "👕": "Clothes", "👖": "Clothes", "🔋": "Batteries", "🪫": "Batteries"}
    BIN_ORDER = ["Organic", "Plastic", "Paper", "Glass", "Metal", "E‑waste", "Light Bulbs", "Clothes", "Batteries"]
    
    if "sg_items" not in st.session_state:
        st.session_state.sg_items = random.sample(list(MASTER.items()), 8)
        st.session_state.sg_bins = [{"header": "Unsorted Items", "items": [i for i, _ in st.session_state.sg_items]}] + [{"header": b, "items": []} for b in BIN_ORDER]
        st.session_state.sg_checked = False

    if not st.session_state.sg_checked:
        st.markdown("Drag each item into the correct bin below. Good luck!")
        st.session_state.sg_bins = sort_items(st.session_state.sg_bins, multi_containers=True, direction="horizontal")
        if st.button("✅ Check Answers", use_container_width=True, type="primary"):
            st.session_state.sg_checked = True
            st.rerun()
    else:
        correct_map, score = dict(st.session_state.sg_items), 0
        for container in st.session_state.sg_bins:
            for itm in container["items"]:
                if container["header"] == correct_map.get(itm): score += 1
        st.subheader(f"📝 Your Score: {score} / 8")
        if score > st.session_state.user_stats.get("game_high_score", 0):
            st.session_state.user_stats["game_high_score"] = score
        if score == 8: st.balloons(); st.success("🏆 Perfect! Add your score to the leaderboard!")
        
        with st.form("leaderboard_form"):
            username = st.text_input("Enter your name for the leaderboard", max_chars=12)
            if st.form_submit_button("Submit Score"):
                if username.strip():
                    stats_manager.add_to_leaderboard(username.strip(), score)
                    st.success(f"Score for {username} submitted!")
                else: st.warning("Please enter a name.")

        if st.button("🔄 Play Again", use_container_width=True):
            for key in ["sg_items", "sg_bins", "sg_checked", "sg_submitted"]: st.session_state.pop(key, None)
            st.rerun()

def render_leaderboard_page():
    st.title("🏆 Community Leaderboard")
    st.markdown("See the top scores from players around the world!")
    scores = stats_manager.get_leaderboard()
    if not scores: st.info("The leaderboard is empty. Be the first to submit a score!")
    else:
        for i, entry in enumerate(scores):
            rank_icon = "🥇" if i == 0 else "🥈" if i == 1 else "🥉" if i == 2 else f"**{i+1}.**"
            st.markdown(f"### {rank_icon} `{entry['username']}` — Score: **{entry['score']}**")

def render_material_hub_page(waste_info: dict):
    st.title("🔬 Material Hub & Decomposition Timeline")
    st.markdown("Explore the lifecycle of different materials.")
    
    decomp_data = get_decomposition_data()
    tabs = st.tabs(["**Decomposition Chart**"] + [f"**{k}**" for k in waste_info.keys()])
    
    with tabs[0]:
        st.subheader("Comparative Decomposition Timeline")
        use_log_scale = st.checkbox("Use logarithmic scale", value=True)
        fig = px.bar(x=decomp_data.keys(), y=decomp_data.values(), log_y=use_log_scale, labels={"x": "Waste Type", "y": "Years to Decompose"}, text_auto=True)
        st.plotly_chart(fig, use_container_width=True)

    for i, (waste_type, info) in enumerate(waste_info.items()):
        with tabs[i+1]:
            st.header(waste_type)
            st.markdown(f"#### Estimated Decomposition Time: **{decomp_data.get(waste_type, 'N/A')} years**")
            col1, col2 = st.columns(2)
            if len(info) > 4: col1.metric("Recycled Into", info[4])
            if len(info) > 5 and info[5] > 0: col2.metric("Energy Saved by Recycling", f"{info[5]}%")
            if len(info) > 3: st.info(f"💡 **Eco-Tip:** {info[3]}")

# NOTICE 1 respected: This is your original, unchanged function logic.
def get_recycling_sites(lat: float, lon: float, radius_km: int = 10) -> list[dict]:
    overpass_url = "https://overpass-api.de/api/interpreter"
    radius_m = int(radius_km * 1000)

    query = f"""
    [out:json][timeout:25];
    (
      node["amenity"="recycling"](around:{radius_m},{lat},{lon});
      way["amenity"="recycling"](around:{radius_m},{lat},{lon});
      rel["amenity"="recycling"](around:{radius_m},{lat},{lon});
    );
    out center tags;
    """

    try:
        res = requests.post(overpass_url, data=query, timeout=30)
        res.raise_for_status()
        data = res.json()
    except Exception as e:
        st.error(f"Overpass API request failed: {e}")
        return []

    from geopy.geocoders import Nominatim
    from geopy.extra.rate_limiter import RateLimiter
    geolocator = Nominatim(user_agent="waste_locator_reverse")
    reverse = RateLimiter(geolocator.reverse, min_delay_seconds=1)

    sites = []
    for el in data.get("elements", []):
        lat_e = el.get("lat") or el.get("center", {}).get("lat")
        lon_e = el.get("lon") or el.get("center", {}).get("lon")
        if lat_e is None or lon_e is None:
            continue

        tags = el.get("tags", {})
        name = tags.get("name") or tags.get("operator") or "Recycling Site"

        # If no address from tags, use reverse geocoding
        addr_parts = [
            tags.get("addr:housenumber"),
            tags.get("addr:street"),
            tags.get("addr:suburb"),
            tags.get("addr:city"),
            tags.get("addr:state"),
            tags.get("addr:postcode"),
        ]
        address = ", ".join(part for part in addr_parts if part)

        if not address:
            try:
                location = reverse((lat_e, lon_e), exactly_one=True, language="en")
                address = location.address if location else "Address not available"
            except Exception:
                address = "Address not available"

        sites.append({
            "name": name,
            "lat": lat_e,
            "lon": lon_e,
            "address": address,
            "tags": tags
        })

    # Remove duplicates
    seen = set()
    unique_sites = []
    for s in sites:
        key = (round(s["lat"], 6), round(s["lon"], 6))
        if key not in seen:
            seen.add(key)
            unique_sites.append(s)
    return unique_sites

from streamlit_geolocation import streamlit_geolocation

def render_nearby_bins_page(classes: list[str]) -> None:
    st.title("📍 Nearby Recycling & Drop‑off Centres")
    st.markdown("Find a disposal site near you. **Use your current location** or **search by city**.")

    location = streamlit_geolocation()
    use_current_loc = st.toggle(
        "Use my current location",
        value=bool(location and location.get("latitude"))
    )

    lat = lon = None
    city = None

    if use_current_loc and location.get("latitude"):
        lat, lon = location["latitude"], location["longitude"]
        st.success(f"Using your location: `{lat:.4f}, {lon:.4f}`")
    else:
        city = st.text_input("Enter a city or locality")
        if st.button("🔍 Search City", use_container_width=True):
            geoloc = Nominatim(user_agent="waste_locator_streamlit")
            loc = geoloc.geocode(city)
            if loc:
                lat, lon = loc.latitude, loc.longitude
                st.success(f"Found location: `{lat:.4f}, {lon:.4f}`")
            else:
                st.warning("City not found. Try a nearby city or correct spelling.")

    radius = st.slider("Search radius (km)", 2, 50, 10)
    waste_filter = st.selectbox("Filter by waste type (optional)", ["All"] + classes, index=0)

    if lat and lon:
        with st.spinner(f"Searching within {radius} km..."):
            sites = get_recycling_sites(lat, lon, radius)

        if not sites:
            st.info("No recycling sites found in this area.")
            return

        if waste_filter != "All":
            sites = [s for s in sites if waste_filter.lower() in str(s["tags"]).lower()]

        st.success(f"Found **{len(sites)}** recycling site(s).")

        st.map({"lat": [s["lat"] for s in sites], "lon": [s["lon"] for s in sites]})

        for s in sites:
            maps_url = f"https://www.google.com/maps/search/?api=1&query={s['lat']},{s['lon']}"
            st.markdown(
                f"**{s['name']}**\n"
                f"- 📍 {s['address']}  \n"
                f"[🗺️ Directions]({maps_url})",
                unsafe_allow_html=True
            )


# NOTICE 1 respected: This is your original, unchanged function logic.
def render_qna_page():
    st.title("🤖 Recycling Q&A with Gemini")
    if not GOOGLE_API_KEY:
        st.error("This feature requires a `GOOGLE_API_KEY`.")
        return
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "Hi! How can I help?"}]
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]): st.markdown(msg["content"])
    
    system_prompt = "You are a helpful, expert assistant on waste management and recycling named 'Eco'. Provide clear, concise, and actionable advice. Use emojis."
    if prompt := st.chat_input("Ask your question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"): st.markdown(prompt)
        with st.spinner("Eco is thinking..."):
            try:
                model = GenerativeModel("gemini-2.5-flash")
                response = model.generate_content(system_prompt + "\n\n" + json.dumps(st.session_state.messages))
                st.session_state.messages.append({"role": "assistant", "content": response.text})
                with st.chat_message("assistant"): st.markdown(response.text)
            except Exception as e: st.error(f"⚠️ AI model error: {e}")

# ─────────────────────────── Main App Logic ───────────────────────────

def main():
    if "user_stats" not in st.session_state: st.session_state.user_stats = {}
    if "lottie_logo" not in st.session_state: st.session_state.lottie_logo = load_lottie(LOTTIE_PATH)
    
    waste_info = ensure_waste_info()
    classes = list(waste_info.keys())
        
    with st.sidebar:
        st.title("♻️ Eco-Sorter")
        page_options = {"Classifier": "🖼️", "Sorting Game": "🎮", "Leaderboard": "🏆", "Nearby Bins": "📍", "Material Hub": "🔬", "Recycling Q&A": "🤖"}
        choice = st.radio("Navigation", page_options.keys(), format_func=lambda x: f"{page_options[x]} {x}", on_change=lambda: st.session_state.pop('last_classification', None))
        
        st.markdown("---")
        # ✨ NEW FEATURE: "Did You Know?" Snippets
        did_you_know_facts = [
            "Recycling one aluminum can saves enough energy to run a TV for 3 hours.",
            "The U.S. throws away enough plastic bottles in a year to circle the Earth four times.",
            "Glass is infinitely recyclable and never loses its quality.",
            "About 85% of textile waste in the U.S. ends up in landfills, but most of it can be recycled.",
            "Decomposition of paper in a landfill produces methane, a greenhouse gas 21 times more potent than carbon dioxide.",
            "Recycling 1 ton of paper saves 17 mature trees, 7,000 gallons of water, and 3 cubic yards of landfill space."
        ]
        st.info(f"**Did you know?**\n\n{random.choice(did_you_know_facts)}", icon="💡")
        
        st.markdown("---")
        st.info("Developed for a greener planet.")

    page_renderers = {
        "Classifier": lambda: render_classifier_page(load_model(), waste_info, classes),
        "Sorting Game": render_sorting_game_page,
        "Leaderboard": render_leaderboard_page,
        "Nearby Bins": lambda: render_nearby_bins_page(classes),
        "Material Hub": lambda: render_material_hub_page(waste_info),
        "Recycling Q&A": render_qna_page,
    }
    page_renderers[choice]()

if __name__ == "__main__":
    main()