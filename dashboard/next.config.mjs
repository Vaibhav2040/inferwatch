/** Static export: FastAPI serves these files, so the demo is one container. */
const nextConfig = {
  output: "export",
  trailingSlash: false,
  images: { unoptimized: true },
  // In `next dev`, proxy API calls to a local uvicorn on :8000.
  ...(process.env.NODE_ENV === "development"
    ? { async rewrites() { return [{ source: "/api/:path*", destination: "http://localhost:8000/api/:path*" }]; } }
    : {}),
};
export default nextConfig;
