import { useEffect, useLayoutEffect, useRef } from 'react';

export default function QuoteList({
  quotes,
  n,
  twoColumn,
  compact = false,
  dense = false,
}) {
  const ulRef = useRef(null);

  // Hide any <li> whose bottom exceeds the nearest A4 page boundary, so
  // quotes are never cut off mid-sentence (in either web preview or PDF).
  // Use the [data-a4-content] ancestor as a stable, media-independent clip.
  const trim = () => {
    if (!ulRef.current) return;
    const lis = ulRef.current.querySelectorAll(':scope > li');
    lis.forEach((li) => {
      li.style.visibility = '';
    });
    let page = ulRef.current.closest('[data-a4-content="true"]');
    if (!page) return;
    const pageRect = page.getBoundingClientRect();
    // Bottom padding inside the A4 content area — keep a small safety margin.
    const clipBottom = pageRect.bottom - 4;
    lis.forEach((li) => {
      const r = li.getBoundingClientRect();
      if (r.bottom > clipBottom) {
        li.style.visibility = 'hidden';
      }
    });
  };

  useLayoutEffect(trim);
  useEffect(() => {
    // Re-trim after fonts settle and on resize (covers the PDF render path,
    // where layout dimensions may change once webfonts have loaded).
    const onLoad = () => trim();
    if (document.fonts && document.fonts.ready) {
      document.fonts.ready.then(trim);
    }
    window.addEventListener('resize', onLoad);
    return () => window.removeEventListener('resize', onLoad);
  }, []);

  if (!quotes || quotes.length === 0) return null;

  const useTwoColumn = twoColumn !== undefined ? twoColumn : quotes.length > 4;
  const useCompact = compact || quotes.length > 6;

  const liSize = dense
    ? 'text-[8px] leading-tight py-0.5'
    : useCompact
      ? 'text-[9px] leading-snug py-0.5'
      : 'text-[10px] leading-relaxed py-1';
  const liGap = useCompact || dense ? 'gap-y-2' : 'gap-3';
  const beforeSize = dense
    ? 'before:text-lg before:left-0.5 before:top-px'
    : useCompact
      ? 'before:text-xl before:left-1 before:top-px'
      : 'before:text-2xl before:left-1.5 before:top-0';

  return (
    <div className="w-full min-w-0">
      {typeof n === 'number' && (
        <div className="text-[9px] uppercase tracking-wide text-brand-muted font-semibold mb-1">
          Citaten {n ? `(n=${n})` : ''}
        </div>
      )}
      <ul
        ref={ulRef}
        className={
          useTwoColumn
            ? `columns-1 gap-x-5 sm:columns-2 print:columns-2 print:gap-x-4 [column-fill:_balance]`
            : `flex flex-col ${liGap} print:gap-y-2`
        }
      >
        {quotes.map((q, idx) => {
          // Twee vormen: een string (Resolu, Immediator) of {text, source}
          // wanneer de extractor een attribution_column meekrijgt.
          const text = typeof q === 'string' ? q : q?.text;
          const source = typeof q === 'string' ? null : q?.source;
          return (
            <li
              key={idx}
              className={`relative text-brand-ink italic border-l-2 border-brand-secondary pl-5 pr-1 ${liSize} break-inside-avoid ${beforeSize} before:content-['\\201C'] before:absolute before:not-italic before:text-brand-secondary before:font-serif before:leading-none after:content-['\\201D'] after:ml-0.5 ${useTwoColumn ? 'mb-3 print:mb-2' : ''}`}
            >
              {text}
              {source && (
                <span className="block not-italic text-brand-muted font-semibold mt-0.5">
                  — {source}
                </span>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
}
