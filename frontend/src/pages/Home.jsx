import React, { useState } from "react";
import Navbar from "../components/Navbar";
import MovieCard from "../components/MovieCard";
import Loader from "../components/Loader";
import { getRecommendations, fetchPosterForTitle } from "../api";

export default function Home() {
  const [userId, setUserId] = useState(1);
  const [k, setK] = useState(10);
  const [loading, setLoading] = useState(false);
  const [recs, setRecs] = useState([]);
  const [error, setError] = useState(null);

  async function handleRecommend(e) {
    e.preventDefault();
    setError(null);
    setLoading(true);

    try {
      const data = await getRecommendations(Number(userId), Number(k));
      const withPosters = await Promise.all(
        data.recommendations.map(async (item) => {
          const poster = await fetchPosterForTitle(item.title);
          return { ...item, poster };
        })
      );
      setRecs(withPosters);
    } catch {
      setError("Backend offline or CORS issue.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="min-h-screen bg-gradient-to-br from-slate-100 to-slate-200">
      <Navbar />

      <main className="max-w-6xl mx-auto px-6 py-10">

        {/* Form Panel */}
        <form
          onSubmit={handleRecommend}
          className="backdrop-blur-xl bg-white/60 border border-white/40 shadow-xl rounded-2xl p-6 flex flex-col sm:flex-row items-center gap-4"
        >
          <input
            value={userId}
            onChange={(e) => setUserId(e.target.value)}
            placeholder="User ID"
            className="px-4 py-2 w-full sm:w-40 border border-gray-300 bg-white/50 rounded-lg focus:ring-2 focus:ring-slate-700"
          />

          <input
            value={k}
            onChange={(e) => setK(e.target.value)}
            placeholder="Top-K"
            className="px-4 py-2 w-full sm:w-40 border border-gray-300 bg-white/50 rounded-lg focus:ring-2 focus:ring-slate-700"
          />

          <button
            className="px-6 py-2 bg-slate-800 text-white rounded-lg shadow hover:bg-slate-900"
          >
            Recommend
          </button>
        </form>

        {/* Results */}
        <div className="mt-10">
          {loading && <Loader text="Fetching recommendations..." />}
          {error && <p className="text-red-600 text-center">{error}</p>}

          {!loading && recs.length > 0 && (
            <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-4 gap-8 mt-6">
              {recs.map((m) => (
                <MovieCard
                  key={m.movieId}
                  poster={m.poster}
                  title={m.title}
                  genres={m.genres}
                  retrieval={m.retrieval_score}
                  rank={m.rank_score}
                />
              ))}
            </div>
          )}
        </div>

      </main>
    </div>
  );
}
