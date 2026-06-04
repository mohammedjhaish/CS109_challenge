/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      colors: {
        ink: "#102a43",
        mist: "#f4f8fb",
        bay: "#176b87",
        emerald: "#087f5b",
        coral: "#f9735b",
        amber: "#f3b33d",
      },
      boxShadow: {
        panel: "0 18px 50px rgba(15, 38, 54, 0.16)",
      },
    },
  },
  plugins: [],
};
