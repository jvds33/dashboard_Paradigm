import { PARADIGMA_LOGO, PARADIGMA_TAGLINE } from '../theme.js';

export default function A4Page({
  children,
  id,
  orientation = 'landscape',
  overflowVisible = false,
  showFooter = true,
}) {
  const isPortrait = orientation === 'portrait';
  const width = isPortrait ? 794 : 1123;
  const height = isPortrait ? 1123 : 794;

  return (
    <div
      id={id}
      data-a4-page="true"
      className="w-full min-h-screen bg-brand-bg flex items-start justify-center p-4 print:p-0 print:min-h-0"
    >
      <div
        data-a4-content="true"
        data-orientation={orientation}
        className={`bg-brand-surface rounded-2xl print:rounded-none flex flex-col shadow-lg print:shadow-none border border-brand-line ${overflowVisible ? 'overflow-visible print:overflow-hidden' : 'overflow-hidden'}`}
        style={{ width, height }}
      >
        <div className="flex-1 min-h-0 flex flex-col" style={{ padding: '26px 44px 14px 44px' }}>
          {children}
        </div>

        {showFooter && (
          <div className="shrink-0 flex items-center justify-between border-t border-brand-line/60 bg-brand-surface px-10 py-2.5">
            <img src={PARADIGMA_LOGO} alt="Paradigma Groep" className="h-5 w-auto" />
            <div className="text-[9px] uppercase tracking-[0.22em] font-semibold text-brand-muted">
              {PARADIGMA_TAGLINE}
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
