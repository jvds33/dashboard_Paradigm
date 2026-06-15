import PageHeader from '../components/PageHeader.jsx';
import NarrativeBlock from '../components/NarrativeBlock.jsx';

export default function SummaryPage({ page, meta, blockComponents }) {
  const blocks = page.blocks || [];

  return (
    <div className="flex flex-col h-full w-full">
      <PageHeader
        title={page.title}
        subtitle={meta?.tenant_name}
        periodLine={meta?.wave_date ? `Golfdatum: ${meta.wave_date}` : null}
      />

      <div className="grid gap-4 mb-4" style={{ gridTemplateColumns: `repeat(${Math.min(blocks.length, 4)}, minmax(0, 1fr))` }}>
        {blocks.map((block, idx) => {
          const Comp = blockComponents[block.type];
          if (!Comp) return null;
          return <Comp key={idx} {...block} />;
        })}
      </div>

      <div className="flex-1 min-h-0" />

      <NarrativeBlock narrative={page.narrative} />
    </div>
  );
}
