import { useState } from "react";
import ResponseCard from "./components/ResponseCard.jsx";

const API_URL = "http://127.0.0.1:8000/generate-response";

function App() {
  const [query, setQuery] = useState("");
  const [mode, setMode] = useState("strict");
  const [response, setResponse] = useState("");
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleGenerateResponse = async () => {
    const trimmedQuery = query.trim();

    if (!trimmedQuery) {
      setError("Please enter a customer complaint before generating a response.");
      setResponse("");
      setDocuments([]);
      return;
    }

    setError("");
    setLoading(true);

    try {
      const apiResponse = await fetch(API_URL, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({ query: trimmedQuery, mode }),
      });

      const data = await apiResponse.json();
      if (!apiResponse.ok) {
        const detail = data?.detail || "Failed to generate response.";
        throw new Error(detail);
      }

      setResponse(data?.response || "No response generated.");
      setDocuments(Array.isArray(data?.documents) ? data.documents : []);
    } catch (err) {
      setError(err.message || "Something went wrong. Please try again.");
      setResponse("");
      setDocuments([]);
    } finally {
      setLoading(false);
    }
  };

  return (
    <main className="page">
      <div className="container">
        <h1>AI-Assisted Customer Support</h1>

        <label htmlFor="query" className="label">
          Customer Complaint
        </label>
        <textarea
          id="query"
          className="query-input"
          rows={6}
          placeholder="Describe the customer issue..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          disabled={loading}
        />

        <label htmlFor="mode" className="label mode-label">
          Response Mode
        </label>
        <select
          id="mode"
          className="mode-select"
          value={mode}
          onChange={(e) => setMode(e.target.value)}
          disabled={loading}
        >
          <option value="strict">Strict</option>
          <option value="friendly">Friendly</option>
        </select>

        <button
          type="button"
          className="generate-btn"
          onClick={handleGenerateResponse}
          disabled={loading}
        >
          {loading ? "Generating..." : "Generate Response"}
        </button>

        {error && <p className="error-text">{error}</p>}

        <ResponseCard response={response} />

        {documents.length > 0 && (
          <section className="documents-section">
            <h2>Retrieved Documents</h2>
            <div className="documents-list">
              {documents.map((doc, index) => {
                const original = doc?.original || {};
                return (
                  <article className="document-card" key={`${original.Trouble || "doc"}-${index}`}>
                    <h3>{original.Trouble || "Unknown issue"}</h3>
                    <p>
                      <strong>Company Response:</strong>{" "}
                      {original["Company Response"] || "No company response available."}
                    </p>
                  </article>
                );
              })}
            </div>
          </section>
        )}
      </div>
    </main>
  );
}

export default App;
