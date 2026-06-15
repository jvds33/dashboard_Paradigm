/** @type {import('tailwindcss').Config}
 *
 * Paradigma Groep brand palette.
 * Source: SpringX-OS/offerte/output/paradigma/brand.json
 *   primary_color:      #1A2D47 (dark navy)
 *   secondary_color:    #243B5C
 *   accent_light_blue:  #9FC5E8
 *   accent_light_green: #7FB5A3
 *   font:               Montserrat
 *   tagline:            "Wij maken Nederland duurzaam inzetbaar"
 */
export default {
  content: ['./index.html', './src/**/*.{js,jsx}'],
  theme: {
    extend: {
      fontFamily: {
        sans: ['Montserrat', 'Inter', 'system-ui', 'Helvetica Neue', 'sans-serif'],
        serif: ['Georgia', 'Times New Roman', 'serif'],
      },
      colors: {
        brand: {
          bg: '#F5F5F7',
          surface: '#FFFFFF',
          ink: '#1A2D47',
          muted: '#5A6478',
          primary: '#1A2D47',
          primaryDark: '#0E1A2B',
          secondary: '#243B5C',
          accent: '#7FB5A3',       // light green (positive / promoters)
          accentBlue: '#9FC5E8',   // light blue (neutral / passive)
          warn: '#E0A64A',
          danger: '#B85C5C',       // muted coral (negative / detractors)
          line: '#D8DCE3',
        },
      },
    },
  },
  plugins: [],
};
