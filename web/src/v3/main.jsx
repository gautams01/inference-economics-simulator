import React from "react";
import ReactDOM from "react-dom/client";
import V3 from "./V3.jsx";

// No StrictMode: in development it runs every memoized computation twice, which doubles the simulation time.
ReactDOM.createRoot(document.getElementById("root")).render(<V3 />);
