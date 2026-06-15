import StackedLikertBar from './StackedLikertBar.jsx';
import QuoteList from './QuoteList.jsx';

export default function ProfessionalsCard({
  rows = [],
  scale = [1, 5],
  quotes = [],
  quotes_n,
  showCounts = false,
}) {
  const hasRows = rows && rows.length > 0;
  const hasQuotes = quotes && quotes.length > 0;
  if (!hasRows && !hasQuotes) return null;

  const quoteCount = typeof quotes_n === 'number' ? quotes_n : quotes.length;

  return (
    <div className="w-full h-full min-h-0 flex flex-col gap-3">
      {hasRows && (
        <div className="min-w-0 shrink-0 w-full">
          <StackedLikertBar rows={rows} scale={scale} showCounts={showCounts} />
        </div>
      )}
      {hasRows && hasQuotes && <div className="border-t border-brand-line" />}
      {hasQuotes && (
        <div className="min-h-0 min-w-0 flex-1 overflow-y-auto print:overflow-visible">
          <QuoteList
            quotes={quotes}
            n={quoteCount}
            twoColumn={quotes.length > 3}
            compact
            dense={quotes.length > 6}
          />
        </div>
      )}
    </div>
  );
}
