using Random
using DelimitedFiles
using LinearAlgebra
using Random
using Statistics

# Generowanie bazy XXZ
function gen_baza_xxz(L::Int; mag=:all)
    # Rozmiar bazy w zależności od trybu
    rozmiar_pelnej_bazy = 1 << L # przesówanie bitowe jedynki w lewo o L mijesc
    if mag == :all
        liczba_stanow = rozmiar_pelnej_bazy
        sektory = 0:L #sektor zdefiniowany przez liczbę N_up w nim
    elseif mag isa Real
        N_up = L/2 + mag # N_up = (N_up+N_down)/2 + (N_up - N_down)/2 
        N_up = Int(N_up) # tka dla pewność
        liczba_stanow = binomial(L, N_up)
        sektory = N_up:N_up #sektor zdefiniowany prz liczbę N_up w nim np.3:3 -> 3
    end
    # Tworzenie baz z uwzgledeniem sektorów magnetyzacji
    baza_int = zeros(Int, liczba_stanow)
    i = 1 # bo Julia
    for N_up_sektor in sektory
        for state in 0:(rozmiar_pelnej_bazy - 1)
            if count_ones(state) == N_up_sektor
                baza_int[i] = state
                i = i + 1
            end
        end
    end
    # Odwzorowanie odworotne stan -> indeks w bazie, zapisanw jako słownik
    indeks_odwrotny = Dict{Int, Int}() # typ słownik w juli
    for (i, state) in enumerate(baza_int)
        indeks_odwrotny[state] = i
    end
    println("LICZBA STANOW: ")
    println(liczba_stanow)
    # Zamiana bazy na zapis binarny
    baza_bit = [string(state, base=2, pad=L) for state in baza_int]
    return baza_int, baza_bit, indeks_odwrotny
end

# Generowanie ham XXZ
function gen_ham_xxz(L::Int, J::Real, Delta::Real, PBC::Bool, baza_int::Vector{Int}, indeks_odwrotny::Dict{Int, Int})
    #tworzenie macierzy Hamiltonianu
    ile_stanow = length(baza_int)
    H = zeros(Float64, ile_stanow, ile_stanow)

    # Liczba połączeń między sąsiednimi spinami
    liczba_polaczen = L - 1
    if PBC == true && L > 2
        liczba_polaczen += 1
    end

    #pętla po stanch
    for i in 1:length(baza_int)
        state = baza_int[i]
        #pętla po możliwych przeskokach
        for bit_s in 0:(liczba_polaczen - 1)
            #struktura poąłczeń (dla PBC ostatni łączy się z pierwszym)
            if bit_s == L - 1 
                bit_t = 0
            else
                bit_t = bit_s + 1
            end
            #odczyt spinów z uzyciem bitowego and (bit&1) 0 = down, 1 = up
            spin_s = (state >> bit_s) & 1
            spin_t = (state >> bit_t) & 1

            # CZĘŚĆ DIAGONALNA
            if spin_s == spin_t
                H[i, i] += (J*Delta)/4
            else
                H[i, i] -= (J*Delta)/4
            end
            # CZĘŚĆ POZADIAGONALNA
            if spin_s != spin_t
                # Zamiana dwóch spinów przez XOR - ⊻ a to | - to or
                new_state = state ⊻ ((1 << bit_s) | (1 << bit_t))
                new_index = indeks_odwrotny[new_state] # Indeks nowego stanu w bazie
                H[new_index, i] += J / 2
            end
        end
    end
    return H
end

# Zapis do pliku .data
function save_data(data, filename)
    folder = raw"C:\Users\aleks\Desktop\PWR\Numeryczne metody badania układów kwantowych\Pro_6_Lanczos\data"
    filename *= ".data"
    filepath = joinpath(folder, filename)
    writedlm(filepath, data)
    println("Zapisano do pliku:")
    println(filepath)
end

# Tworzenie wektora losowego znormalizowanego z rozkładme jednostajny
function losuj_q1(n::Int)
    q1 = (2 .* rand(n) .- 1) .+ im .* (2 .* rand(n) .- 1)
    q1 = q1 / norm(q1)
    return q1
end

# Tworzenie wektora losowego znormalizowanego z rozkładme Gaussa
function losuj_q1_gauss(n::Int)
    q1 = randn(n) .+ im .* randn(n)
    q1 = q1 / norm(q1)
    return q1
end

# Algorytm Lanczosa
function lanczos(A, q0, q1, beta1, m::Int)
    # Tworzymy macierz T tej samej wielkości co A
    n = size(A, 1)
    max_iter = min(n, m)
    # Normalizujemy wektor początkowy q₁
    q = ComplexF64.(q1)
    q = q / norm(q)
    # println("norma_na_początku_lanczosa = ", norm(q))
    # Początkowy poprzedni wektor q₀
    q_previous = ComplexF64.(q0)
    # Początkowa wartość β₁
    beta = zeros(Float64, n)
    beta[1] = Float64(beta1)
    # Macierz wektorów Lanczosa ; Q = [q₁ q₂ ... qₙ]
    Q = zeros(ComplexF64, n, max_iter)
    Q[:, 1] = q
    # Współczynniki macierzy trójdiagonalnej - T
    alpha = zeros(Float64, n)
    energie = zeros(Float64, max_iter, 2)

    for j in 1:max_iter
        # println("\n==============================")
        # println("ITERACJA: ", j)
        # println("==============================")
        # println("q_$(j - 1) = ")
        # display(q_previous)
        # println("q_$j = ")
        # display(q)
        # println("beta_$j = ", beta[j])
        # αⱼ = qⱼᵀ A qⱼ
        alpha[j] = real(dot(q, A * q))
        # println("alpha_$j = ", alpha[j])
        T_j = SymTridiagonal(alpha[1:j], beta[2:j])
        energie[j, 1] = j
        energie[j, 2] = eigmin(T_j)
        # wⱼ₊₁ = A qⱼ - βⱼ qⱼ₋₁ - αⱼ qⱼ
        w = A * q - beta[j] * q_previous - alpha[j] * q
        # println("w_$(j + 1) = ")
        # display(w)
        if j < max_iter 
            # βⱼ₊₁ = ||wⱼ₊₁||
            beta[j + 1] = norm(w)
            # println("beta_$(j + 1) = ", beta[j + 1])
            if beta[j + 1] < 1e-14 # jesil beta robi się zamałe algorytm się zatrzymuje 
                T = SymTridiagonal(alpha[1:j], beta[2:j])
                return T, Q[:, 1:j], energie[1:j, :]
            end
            # qⱼ₊₁ = wⱼ₊₁ / βⱼ₊₁
            q_next = w / beta[j + 1]
            # println("q_$(j + 1) = ")
            # display(q_next)
            # Zapisujemy qⱼ₊₁ w macierzy Q
            Q[:, j + 1] = q_next
            # Przygotowujemy następną iterację
            q_previous = q
            q = q_next
        end
    end
    # Budujemy macierz trójdiagonalną
    T = SymTridiagonal(alpha[1:max_iter], beta[2:max_iter])
    return T, Q[:, 1:max_iter], energie
end

# Ciepło właściwe z ED
function Cv_ED(energie_ED, T, L)
    # Wagi Boltzmanna
    wagi = exp.(-(energie_ED .- minimum(energie_ED)) ./ T)
    Z = sum(wagi)
    # Wartości oczekiwane energii
    E = sum(energie_ED .* wagi ./ Z)
    E2 = sum(energie_ED.^2 .* wagi ./ Z)
    Cv = (E2 - E^2) / (L * T^2)
    return Cv
end

# Ciepło właściwe z Lanczosa - wskończonej temperturze
function Cv_Lanczos(energie_Lanczos, wagi_Lanczos, T, L)
    # Wagi Boltzmanna z uwzględnieniem wag Lanczosa
    # dodatkoawy czynnik wagi_Lanczos jest wrzucony do tej funkcji z maina
    wagi = wagi_Lanczos .* exp.(-(energie_Lanczos .- minimum(energie_Lanczos)) ./ T)
    Z = sum(wagi)
    # Wartości oczekiwane energii
    E = sum(energie_Lanczos .* wagi ./ Z)
    E2 = sum(energie_Lanczos.^2 .* wagi ./ Z)
    Cv = (E2 - E^2) / (L * T^2)
    return Cv
end

# ==================================================================================================
function main()
    # # zad 6.1 - jak działa Lancczos
    # J = 1.0
    # Delta = 0.0
    # # mag = 0
    # mag = :all
    # PBC = false
    # # Długość łancucha XXZ
    # #L_values = [12]
    # L_values = [6,7,8,9,10,11,12]
    # # SPrawdazne wielkość macierzy po lanczosie - liczba kroków Lanczosa
    # m_values = collect(2:100)
    # #m_values = [2, 3, 4, 10]

    # for L in L_values
    #     println("L = ", L)
    #     wyniki = zeros(Float64, length(m_values), 5)  # Macierz na wyniki porównania energii
    #     widma_Lanczos = fill(NaN, maximum(m_values), length(m_values))

    #     # Baza
    #     baza_int, baza_bit, indeks_odwrotny = gen_baza_xxz(L; mag=mag)
    #     save_data(hcat(1:length(baza_int), baza_int, baza_bit), "Baza_L$(L)_mag$(mag)")

    #     # ED
    #     H = gen_ham_xxz(L, J, Delta, PBC, baza_int, indeks_odwrotny)
    #     println("Diagonalizacja H trwa...")
    #     energie_ED = eigvals(Symmetric(H))
    #     E0_ED = energie_ED[1]
    #     save_data(energie_ED, "Energie_ED_L$(L)_Delta$(Delta)_J$(J)_mag$(mag)_PBC$(PBC)")

    #     # LANCZOS
    #     n = size(H, 1)
    #     q0 = zeros(ComplexF64, n)
    #     q1 = losuj_q1_gauss(n)
    #     save_data(hcat(1:n, real.(q1), imag.(q1)), "q1_L$(L)_Delta$(Delta)_J$(J)_mag$(mag)_PBC$(PBC)")
    #     beta1 = 0.0
    #     # Pętla po liczbie iteracji Lanczosa
    #     for (i, m) in enumerate(m_values)
    #         println("m: ", m)
    #         T, Q, energie = lanczos(H, q0, q1, beta1, m)
    #         #save_data(Matrix(T), "T_Lanczos_L$(L)_Delta$(Delta)_J$(J)_mag$(mag)_PBC$(PBC)_m$(m)")
    #         energie_Lanczos = eigvals(T)
    #         widma_Lanczos[1:length(energie_Lanczos), i] = energie_Lanczos

    #         # Zapis wyników porównania
    #         wyniki[i, 1] = m
    #         wyniki[i, 2] = size(T, 1)
    #         wyniki[i, 3] = energie_ED[1]
    #         wyniki[i, 4] = energie_Lanczos[1] 
    #         wyniki[i, 5] = abs(energie_Lanczos[1] - energie_ED[1]) 
    #         println("Roznica energii = ", wyniki[i, 5])
    #     end
    #     # Zapis widm Lanczosa
    #     save_data(widma_Lanczos, "Energie_Lanczos_L$(L)_Delta$(Delta)_J$(J)_mag$(mag)_PBC$(PBC)")
    #     # Zapis porównania ED z metodą Lanczosa
    #     save_data(wyniki, "E0_porownanie_L$(L)_Delta$(Delta)_J$(J)_mag$(mag)_PBC$(PBC)")
    # end


    # # zad 6.2 - ciepło właściwe
    J = 1.0
    Delta = 0.0
    # mag = 0
    mag = :all
    PBC = false
    # Długość łancucha XXZ
    L_values = [6,7,8,9,10,11,12]
    # Parametry Lanczosa m - liczba korków Lanczos; R - ile stanów początkowych do liczenia Cv 
    m = 10
    R = 20
    # Zakres temperatur
    T_values = collect(0.05:0.01:3.0)

    for L in L_values
        println("L = ", L)
        # tablice na wyniki
        wyniki = zeros(Float64, length(T_values), 3)
        #pomicne tablice
        energie_Lanczos = Float64[]
        wagi_Lanczos = Float64[]

        # Baza
        baza_int, baza_bit, indeks_odwrotny = gen_baza_xxz(L; mag=mag)
        #save_data(hcat(1:length(baza_int), baza_int, baza_bit), "Baza_L$(L)_mag$(mag)")

        # ED
        H = gen_ham_xxz(L, J, Delta, PBC, baza_int, indeks_odwrotny)
        println("Diagonalizacja H trwa...")
        energie_ED = eigvals(Symmetric(H))
        #save_data(energie_ED, "Energie_ED_L$(L)_Delta$(Delta)_J$(J)_mag$(mag)_PBC$(PBC)")

        # LANCZOS
        n = size(H, 1)
        q0 = zeros(ComplexF64, n)
        beta1 = 0.0
        # Pętla po realizacjach Lanczosa
        for r in 1:R
            q1 = losuj_q1_gauss(n)
            save_data(hcat(1:n, real.(q1), imag.(q1)), "q1_L$(L)_Delta$(Delta)_J$(J)_mag$(mag)_PBC$(PBC)")

            T, Q, energie = lanczos(H, q0, q1, beta1, m)
            diago_T = eigen(T)
            energie_r = diago_T.values
            wektory_r = diago_T.vectors

            wagi_r = abs2.(wektory_r[1, :]) # Wagi Lanczosa, ten dodatkowy człon

            append!(energie_Lanczos, energie_r)
            append!(wagi_Lanczos, wagi_r)
        end

        # Liczenie Cv na dwa sposóby
        for (i, temp) in enumerate(T_values)
            cv_ED = Cv_ED(energie_ED, temp, L)
            cv_Lanczos = Cv_Lanczos(energie_Lanczos, wagi_Lanczos, temp, L)
            # Zapis wyników
            wyniki[i, 1] = temp
            wyniki[i, 2] = cv_Lanczos
            wyniki[i, 3] = cv_ED
        end
        save_data(wyniki, "Cv_L$(L)_Delta$(Delta)_J$(J)_mag$(mag)_PBC$(PBC)_m$(m)_R$(R)")
    end


end

main()