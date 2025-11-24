import axios from "axios";

// Backend URL
const BACKEND = import.meta.env.VITE_BACKEND_URL || "http://127.0.0.1:8000";

// TMDB Key
const TMDB_KEY = import.meta.env.VITE_TMDB_KEY || "a9bd68e892ac0dc095311905e5f2f3ab";

// Build TMDB search URL
const tmdbSearchUrl = (query) =>
  `https://api.themoviedb.org/3/search/movie?api_key=${TMDB_KEY}&query=${encodeURIComponent(
    query
  )}&include_adult=false`;

// Build TMDB poster URL
const tmdbImage = (path) =>
  path ? `https://image.tmdb.org/t/p/w500${path}` : null;

/* ==============================
   GET RECOMMENDATIONS FROM BACKEND
   ============================== */
export async function getRecommendations(userId, k = 10) {
  const resp = await axios.post(`${BACKEND}/recommend`, { userId, k });
  return resp.data;
}

/* ==============================
   FETCH POSTER FOR A MOVIE TITLE
   ============================== */
export async function fetchPosterForTitle(title) {
  if (!TMDB_KEY) return null;

  // Remove "(1998)" from title to match TMDB format
  const cleanTitle = title.replace(/\(\d{4}\)/, "").trim();

  // Check cache
  const key = `tmdb:${cleanTitle}`;
  const cached = sessionStorage.getItem(key);
  if (cached) return JSON.parse(cached);

  try {
    const res = await axios.get(tmdbSearchUrl(cleanTitle));

    const results = res.data?.results || [];
    if (!results.length) {
      sessionStorage.setItem(key, JSON.stringify(null));
      return null;
    }

    const best = results[0];
    const poster = tmdbImage(best.poster_path);

    // Save to session cache
    sessionStorage.setItem(key, JSON.stringify(poster));

    return poster;
  } catch (err) {
    return null;
  }
}
