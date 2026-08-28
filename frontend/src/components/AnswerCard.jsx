function AnswerCard({ title, answer }) {
  return (
    <div className="answer-card">

      <h3>{title}</h3>

      <div className="answer-content">
        {answer ? (
          <p>{answer}</p>
        ) : (
          <p>
            No model response available.
          </p>
        )}
      </div>

    </div>
  );
}

export default AnswerCard;