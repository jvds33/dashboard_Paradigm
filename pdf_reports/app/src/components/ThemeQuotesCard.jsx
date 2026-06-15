export default function ThemeQuotesCard({ themes = [] }) {
  return (
    <div className="grid grid-cols-2 gap-4 w-full">
      {themes.map((theme) => (
        <div
          key={theme.name}
          className="bg-brand-bg border-l-4 border-brand-secondary rounded-r-lg px-4 py-3"
        >
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-sm font-semibold text-brand-primary">{theme.name}</h3>
            <span className="text-[10px] text-brand-muted bg-brand-surface border border-brand-line rounded-full px-2 py-0.5 font-medium">
              {theme.count} reacties
            </span>
          </div>
          <ul className="space-y-1.5">
            {(theme.quotes || []).map((q, idx) => (
              <li
                key={idx}
                className="text-[11px] text-brand-ink italic leading-snug before:content-['“'] before:mr-0.5 after:content-['”'] after:ml-0.5"
              >
                {q}
              </li>
            ))}
          </ul>
        </div>
      ))}
    </div>
  );
}
