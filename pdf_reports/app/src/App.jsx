import { useEffect, useState } from 'react';
import GenericReport from './reports/GenericReport.jsx';

export default function App() {
  const params = new URLSearchParams(window.location.search);
  const label = params.get('label') || 'immediator';
  const id = params.get('id') || 'demo';
  const requestKey = `${label}_${id}`;

  const [state, setState] = useState({
    key: requestKey,
    data: null,
    error: null,
    loading: true,
  });

  useEffect(() => {
    let cancelled = false;

    fetch(`/data/${requestKey}.json`)
      .then((res) => {
        if (!res.ok) throw new Error(`Rapport niet gevonden: ${requestKey}`);
        const ct = res.headers.get('content-type') || '';
        if (!ct.includes('application/json')) {
          throw new Error(`Rapport niet gevonden: ${requestKey}`);
        }
        return res.json();
      })
      .then((json) => {
        if (!cancelled) {
          setState({ key: requestKey, data: json, error: null, loading: false });
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setState({ key: requestKey, data: null, error: err.message, loading: false });
        }
      });

    return () => {
      cancelled = true;
    };
  }, [requestKey]);

  if (state.loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-brand-bg">
        <div className="text-brand-muted text-sm">Rapport laden...</div>
      </div>
    );
  }

  if (state.error) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-brand-bg">
        <div className="text-brand-danger text-sm">{state.error}</div>
      </div>
    );
  }

  return <GenericReport data={state.data} />;
}
