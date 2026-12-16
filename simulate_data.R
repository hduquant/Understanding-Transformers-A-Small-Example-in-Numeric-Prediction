set.seed(1)

n <- 1000
p <- 20

# Generate predictors
X <- matrix(rnorm(n * p), nrow = n, ncol = p)
colnames(X) <- paste0("X", 1:p)

df <- as.data.frame(X)

# Nonlinear DGP with only ONE interaction
y <- with(df,
          2 * X1^2 +                 # quadratic
            sin(X2) +                # periodic nonlinear
            exp(X3 / 3) +           # exponential
            log(abs(X4) + 1) +      # log transform
            X5^3 * 0.4 +            # cubic
            cos(X6) +               # cosine
            sqrt(abs(X7)) +         # root transform
            tanh(X8) +              # saturation
            X9 * X10 +              # single interaction term
            X10^2 +                 # additional nonlinear main effect
            rnorm(n, sd = 1)        # noise
)

df$y <- y

data<-cbind(y,X)

write.csv(data, file = "data.csv", row.names = FALSE)
