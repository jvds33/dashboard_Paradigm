import { PARADIGMA } from '../theme.js';

/**
 * Compact info-callout used to explain methodology / scale / formula
 * directly on a slide. Optimized for print: small footprint, primary
 * colour text, accent-blue tinted background.
 *
 * Set emphasis=true for a roomier call-out with a titled block body; use
 * blank lines in children for multiple paragraphs.
 *
 * Usage:
 *   <MethodologyCallout title="Wat is NPS?">
 *     De Net Promoter Score is …
 *   </MethodologyCallout>
 */
export default function MethodologyCallout({ title, children, icon = 'i', emphasis = false }) {
  const body = String(children ?? '').trim();
  const paragraphs = body ? body.split(/\n\n+/).filter(Boolean) : [];

  if (emphasis) {
    return (
      <div
        className="flex items-start gap-4 rounded-xl px-5 py-4 border"
        style={{
          background: 'rgba(159, 197, 232, 0.12)',
          borderColor: PARADIGMA.accentBlue,
        }}
      >
        <div
          aria-hidden
          className="shrink-0 mt-0.5 flex items-center justify-center rounded-full"
          style={{
            width: 24,
            height: 24,
            background: PARADIGMA.secondary,
            color: '#FFFFFF',
            fontSize: 13,
            fontWeight: 700,
            fontFamily: 'serif',
          }}
        >
          {icon}
        </div>
        <div className="min-w-0 flex-1 space-y-2.5">
          {title && (
            <h3 className="text-sm font-semibold text-brand-primary leading-snug">{title}</h3>
          )}
          {paragraphs.length > 0
            ? paragraphs.map((p, i) => (
                <p key={i} className="text-[12px] leading-relaxed text-brand-primary">
                  {p}
                </p>
              ))
            : body && (
                <p className="text-[12px] leading-relaxed text-brand-primary">{body}</p>
              )}
        </div>
      </div>
    );
  }

  return (
    <div
      className="flex items-start gap-3 rounded-xl px-4 py-2.5 border"
      style={{
        background: 'rgba(159, 197, 232, 0.10)',
        borderColor: PARADIGMA.accentBlue,
      }}
    >
      <div
        aria-hidden
        className="shrink-0 mt-[2px] flex items-center justify-center rounded-full"
        style={{
          width: 18,
          height: 18,
          background: PARADIGMA.secondary,
          color: '#FFFFFF',
          fontSize: 11,
          fontWeight: 700,
          fontFamily: 'serif',
        }}
      >
        {icon}
      </div>
      <p className="text-[10.5px] leading-snug text-brand-primary">
        {title && <span className="font-semibold">{title} — </span>}
        {children}
      </p>
    </div>
  );
}
