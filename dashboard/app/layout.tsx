import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "InferWatch · Monitored ML inference",
  description: "Emotion classification served with ONNX Runtime and FastAPI, with live latency, throughput and drift monitoring.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
