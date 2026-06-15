import PageHeader from '../components/PageHeader.jsx';
import NarrativeBlock from '../components/NarrativeBlock.jsx';
import ThemeQuotesCard from '../components/ThemeQuotesCard.jsx';

export default function OpenAnswersPage({ page, meta }) {
  const block = (page.blocks || []).find((b) => b.type === 'open_answers');
  const themes = block?.themes || page.themes || [];

  return (
    <div className="flex flex-col h-full w-full">
      <PageHeader title={page.title} subtitle={meta?.tenant_name} />
      <div className="flex-1 min-h-0 overflow-hidden">
        <ThemeQuotesCard themes={themes} />
      </div>
      <NarrativeBlock narrative={page.narrative} />
    </div>
  );
}
