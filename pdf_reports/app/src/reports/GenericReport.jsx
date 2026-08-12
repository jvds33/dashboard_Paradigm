import A4Page from '../components/A4Page.jsx';
import CoverPage from '../pages/CoverPage.jsx';
import SummaryPage from '../pages/SummaryPage.jsx';
import BlockPage from '../pages/BlockPage.jsx';
import OpenAnswersPage from '../pages/OpenAnswersPage.jsx';
import MultiBlockPage from '../pages/MultiBlockPage.jsx';
import VerticalStackPage from '../pages/VerticalStackPage.jsx';
import TopThemesPage from '../pages/TopThemesPage.jsx';
import NPSDriversPage from '../pages/NPSDriversPage.jsx';
import KPICard from '../components/KPICard.jsx';
import NPSGauge from '../components/NPSGauge.jsx';
import DistributionBar from '../components/DistributionBar.jsx';
import HorizontalBars from '../components/HorizontalBars.jsx';
import LikertHeatmap from '../components/LikertHeatmap.jsx';
import ThemeQuotesCard from '../components/ThemeQuotesCard.jsx';
import RespondentTiles from '../components/RespondentTiles.jsx';
import RespondentDonut from '../components/RespondentDonut.jsx';
import CategoricalDonut from '../components/CategoricalDonut.jsx';
import PeriodBar from '../components/PeriodBar.jsx';
import AttentionList from '../components/AttentionList.jsx';
import StackedLikertBar from '../components/StackedLikertBar.jsx';
import QuoteList from '../components/QuoteList.jsx';
import ProfessionalsCard from '../components/ProfessionalsCard.jsx';
import TopThemesEditorial from '../components/TopThemesEditorial.jsx';

const PAGE_TEMPLATES = {
  CoverPage,
  SummaryPage,
  BlockPage,
  OpenAnswersPage,
  MultiBlockPage,
  VerticalStackPage,
  TopThemesPage,
  NPSDriversPage,
};
const BLOCK_COMPONENTS = {
  kpi: KPICard,
  nps: NPSGauge,
  distribution: DistributionBar,
  service_flags: HorizontalBars,
  functiegroep: HorizontalBars,
  likert: LikertHeatmap,
  open_answers: ThemeQuotesCard,
  respondent_tiles: RespondentDonut,
  categorical: CategoricalDonut,
  period_counts: PeriodBar,
  attention_list: AttentionList,
  stacked_likert: StackedLikertBar,
  quote_list: QuoteList,
  professionals_card: ProfessionalsCard,
  top_themes: TopThemesEditorial,
};

export default function GenericReport({ data }) {
  const pages = Array.isArray(data?.pages) ? [...data.pages] : [];
  const npsIndex = pages.findIndex((p) => p?.id === 'nps');
  const openAnswersIndex = pages.findIndex((p) => p?.id === 'open_antwoorden');

  if (npsIndex !== -1 && openAnswersIndex !== -1 && openAnswersIndex !== npsIndex + 1) {
    const [openAnswersPage] = pages.splice(openAnswersIndex, 1);
    const targetIndex = pages.findIndex((p) => p?.id === 'nps') + 1;
    pages.splice(targetIndex, 0, openAnswersPage);
  }

  return (
    <>
      {pages.map((page) => {
        const PageTpl = PAGE_TEMPLATES[page.template];
        if (!PageTpl) return null;
        return (
          <A4Page key={page.id} id={page.id} orientation={page.orientation || 'landscape'}>
            <PageTpl page={page} meta={data.meta} blockComponents={BLOCK_COMPONENTS} />
          </A4Page>
        );
      })}
    </>
  );
}
