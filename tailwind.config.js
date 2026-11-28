/** @type {import('tailwindcss').Config} */
module.exports = {
  content: [
    "./app.py",
    "./pages/**/*.py",
    "./src/ui/**/*.py",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["Inter", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"],
      },
      borderRadius: {
        glass: "16px",
      },
    },
  },
  corePlugins: {
    preflight: false,
  },
  plugins: [],
};
