import React from "react";
import { motion } from "framer-motion";

export default function MovieCard({ poster, title, genres, retrieval, rank }) {
  return (
    <motion.div
      whileHover={{ scale: 1.03 }}
      transition={{ duration: 0.25 }}
      className="backdrop-blur-xl bg-white/60 border border-white/40 rounded-2xl shadow-lg overflow-hidden"
    >
      {/* Poster */}
      <div className="h-64 bg-slate-100 flex items-center justify-center overflow-hidden">
        {poster ? (
          <img src={poster} className="w-full h-full object-cover" alt={title} />
        ) : (
          <div className="text-sm text-slate-500">No Poster Available</div>
        )}
      </div>

      {/* Text */}
      <div className="p-4">
        <div className="font-semibold text-gray-800 line-clamp-2">{title}</div>
        <div className="text-xs text-slate-500 mt-1">{genres.join(", ")}</div>

        <div className="flex justify-between text-xs mt-3 text-gray-700">
          <span className="font-medium">Rank: {rank.toFixed(3)}</span>
          <span className="font-medium">Retrieval: {retrieval.toFixed(3)}</span>
        </div>
      </div>
    </motion.div>
  );
}
