import React from "react";

export default function Loader({ text = "Loading..." }) {
  return (
    <div className="flex flex-col items-center justify-center py-10">
      <div className="w-10 h-10 border-4 border-slate-300 border-t-slate-700 rounded-full animate-spin"></div>
      <p className="mt-4 text-sm text-slate-700 font-medium">{text}</p>
    </div>
  );
}
