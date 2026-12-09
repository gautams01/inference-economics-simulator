// Background job: the 12-month commitment plan and the baseline comparison, off the page's main thread.
import { backgroundPlan } from "./sim.js";

self.onmessage = e => self.postMessage(backgroundPlan(e.data));
