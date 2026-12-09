import React from "react";
import ReactDOM from "react-dom/client";
import V4 from "./V4.jsx";

// No StrictMode: in development it runs every memoized computation twice, which doubles the simulation time.
ReactDOM.createRoot(document.getElementById("root")).render(<V4 />);
