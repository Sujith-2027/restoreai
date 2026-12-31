    # ── If no GPS co-ords, geocode city name via free Nominatim ─────────────
    if not user_lat or not user_lon:
        try:
            geo_url = (
                "https://nominatim.openstreetmap.org/search"
                f"?q={urllib.parse.quote(', '.join(filter(None, [area, city, 'India'])))}"
                "&format=json&limit=1"
            )

            geo_r = req_lib.get(
                geo_url,
                timeout=8,
                headers={"User-Agent": "ReStoreAI/1.0"}
            )

            geo_r.raise_for_status()
            geo_data = geo_r.json()

            if geo_data:
                user_lat = float(geo_data[0]["lat"])
                user_lon = float(geo_data[0]["lon"])
                print(f"✅ Nominatim geocoded {city}: {user_lat},{user_lon}")

        except Exception as e:
            print(f"⚠️ Nominatim geocode failed: {e}")
            user_lat, user_lon = 19.0760, 72.8777

    if not user_lat or not user_lon:
        user_lat, user_lon = 19.0760, 72.8777