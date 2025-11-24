import React from "react";

export default function Navbar() {
  return (
    <nav className="backdrop-blur-lg bg-white/60 border-b border-white/40 shadow-sm">
      <div className="max-w-6xl mx-auto px-6 py-4 flex items-center justify-between">
        <h1 className="text-xl font-semibold text-slate-800 drop-shadow-sm">
          Recommender Demo
        </h1>
        <p className="text-sm text-slate-600">
          Two-Tower • FAISS • LightGBM
        </p>
      </div>
    </nav>
  );
}
