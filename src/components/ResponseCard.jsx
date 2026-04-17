function ResponseCard({ response }) {
  if (!response) return null;

  return (
    <section className="response-card">
      <h2>AI Generated Response</h2>
      <p>{response}</p>
    </section>
  );
}

export default ResponseCard;
