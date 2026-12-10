import React from "react";
import ReactDOM from "react-dom/client";
import { inject } from "@vercel/analytics";
import V4 from "./V4.jsx";

// Vercel Web Analytics (page views); skipped on the GitHub Pages copy, which has no Vercel endpoint.
if (!location.hostname.endsWith("github.io")) inject();

// No StrictMode: in development it runs every memoized computation twice, which doubles the simulation time.
ReactDOM.createRoot(document.getElementById("root")).render(<V4 />);
